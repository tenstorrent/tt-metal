# Task 1420: HyperFlow with the authors' code at 4 s, beside ours

All times PST (the host clock and the logs are UTC: subtract 8 h).

## The order
- User msg 3552: "We need to make sure our hyperflow is as sharp and flicker-free as nvidia".
- Changed by user msg 3556 (22:25 PST 12-06): "ok CPU is as good as nvidia, but let's compare the same shapes. let's say 4s."
  So: no GPU hunt and no 10 s sizing. The CPU run of the authors' code stands in for NVIDIA. Shape: 4 s = 107 frames,
  1344x768, hedgehog start picture ex4, seed 44, then 42 and 43, 8 forwards. Fur detail read at frames 8 / 24 / 96.
- This task submits no device job. no_push: reads, CPU renders and notes only.

## What runs now
- `ttp detach chain1420c` (started 23:24 PST 12-06; chain pid 1214517): `tt-project/t1420/chain1420.sh`, seeds 44, 42, 43
  one after another. Log `tt-project/state/runs/5119/chain1420c.log`, rc `tt-project/state/runs/5119/chain1420c.rc`.
  (`chain1420` and `chain1420b` were stopped by me, rc 137: not failures.)
- Seed 44 render: python pid in `/home/smarton/fasth3/data/t1420/ref-s44/pid`; log `/home/smarton/fasth3/data/t1420/ref-s44.log`
  and `ref-s44/run.log`; rows in `ref-s44/progress.jsonl`; `ref-s44/DONE` when it ends.
- 12 threads on CPUs 48-63 through fasth3-cpu (`FASTH3_CPU_THREAD_CAP=12 FASTH3_CPU_LIST=48-63`, set in `refrun1420.sh`;
  `REF_THREADS`, `REF_CPUS` change them), fp32, dense attention in query-row chunks (ADDENDUM).
- Why the relaunch: `chain1420b` ran 8 threads on CPUs 16-23 (the wrapper's default). Task 1412's ComfyUI render is pinned to
  the same 8 CPUs and every task's fasth3-cpu batch lands there. Measured 23:17 and 23:21 PST 12-06 (10 s and 8 s samples of
  /proc): my render got 1.8 to 2.0 cores of 8 (each thread 22-25%), task 1412's 1.95; all 32 of our CPUs under 3% idle
  (load average about 107: other projects' builds and tests at nice 19, daemons at nice 0). At that share a forward
  would have taken about 9 h or more. The first forward of `chain1420b` had run 9 min when I stopped it; the text stage
  (773 s; 446 s on 12-02) is kept in `ref-s44/text-state.pt` and is not run again.
- Relaunch checked 23:27-23:28 PST 12-06: `run.log` says "conditioning read from text-state.pt", components loaded in 64 s,
  the pipeline call began 23:26:49 PST; render pid 1301453, `Cpus_allowed_list` 48-63, 141 GB held. A 10 s sample of
  /proc: the render got 4.61 cores (12 threads at 0.36-0.42 each), against 2.0 before; all four of our CPU groups still
  under 1 core idle of 8 (load average 142). CPUs 48-63 are the hyperthreads of 16-31, so 4.6 is not 4.6 free cores.
- Projection before forward 1 ends (an estimate, not a measurement): 2.3 h a forward was the figure for 8 free cores;
  at 4.6 shared cores that is 4 to 6 h a forward, 32 to 48 h for the 8 forwards of seed 44, less if the other
  projects' builds end. The chain posts the measured projection after forward 1 (`ROWS ref-s44 projected: ...`).
  The first run's noise lines (23:18 PST) read "equal" for all three draws; the relaunch prints them again when its
  first forward starts.
- Seeds 42 and 43 at this rate: two more days each. They stay in the chain, but they do not fit the user's hours.
- A faster route this task did not take (outside its spec's host rules: "CPU work through harness/bin/fasth3-cpu on our
  cores, at most 12 threads"): a whole exabox node's CPUs through Slurm, one forward per batch of at most 30 minutes,
  replaying `forwardNN.pt`; the authors' weights (text encoder, transformer, VAE) and the venv would have to be staged
  under /data/smarton/fasth3/ first. Named for the coordinator in the hand-off.
- Memory: the render holds about 140 GB; the runner ends itself (exit 75) under 60 GB available; forwards on disk
  (`forwardNN.pt`) are replayed on a relaunch of the same chain under a new detach name (`chain1420d`).

## Next step (exact)
1. When `/home/smarton/fasth3/data/t1420/ref-s44/DONE` exists the chain runs `tt-project/t1420/post1420.sh 44` by itself:
   the one encode, diff video, stacked video, 2x crops and measures land in `/home/smarton/fasth3/data/t1420/post-s44/`
   (`perframe.txt`, `first.txt`, `dark.txt`, `pub.json`, `stack-ref-s44.mp4`, `diff-ref-s44.mp4`, `crops-ref-s44.png`).
2. Check in `ref-s44/run.log`: the `noise ...: the tree's ... equal` lines (start noise loaded as made by the tree) and the
   `chunked attention:` line.
3. Our clip of the same seed, length and start noise (a 4 s device HyperFlow clip, 107 frames): none existed in
   `/home/smarton/chat-run/cb` at 23:14 PST 12-06, the coordinator has sent no path, and tasks 1417, 1418 and 1424 render
   none (read 23:29 PST 12-06). It needs a device job, which this task does not submit: a follow-up in the hand-off.
   With a path:
   `DIRECT=1 OUT=/home/smarton/fasth3/data/t1420/pairs-s44 tt-project/t1420/post1420.sh 44 ours-s44=<clip.mp4>`
   then judge P1-P4 of `RULE-1420.txt`. Without one: context rows only (our 10 s served clips, named with date), no verdict.
4. Look at the stacked video and the crops before any number is quoted (P4). Then `ROWS ref-s44 ...` note with paths.
5. Seeds 42 and 43 follow in the same chain; if hours do not allow, say so.

## Files
- `RULE-1420.txt` sha256 2a03b3c526da039d0add7d4f921e88e9df980dae93b334ead79262f5f5a8e9b9, written 22:38 PST 12-06 before
  any frame; never rewritten.
- `ADDENDUM-1420-sdpa.txt` sha256 057edaa008affc01d9119268ede5d47ce0f9e8738db112727903e60ac869f29e, written 22:46 PST 12-06.
  Slip: its text says "about 23:05 PST"; 22:46 PST is right. Not rewritten.
- `ref1420.py` runner, `refrun1420.sh` wrapper, `chain1420.sh` chain, `noise1420.py` start noise, `sdpa_test1420.py`.
- `post1420.sh` post step (self-tested 23:09 PST 12-06 into `/home/smarton/fasth3/data/t1420/post-sselftest/`).
- `perframe1420.py`, `first1420.py`, `dark1420.py`: copies of `/home/smarton/chat-run`'s measures with frame 96 in place
  of 120 (the one change; named in each file's first line). `pub1420.py`: whole-frame figures for published clips.

## Start noise (the ltx-rt tree's own noise call, host only; tree 74d30a3909cd, torch 2.14.0+cpu, blx04)
- seed 44, made 22:42 PST 12-06, `/home/smarton/fasth3/data/t1420/noise-s44/`:
  sha256 over the tree's rows (condition, video, audio) 09bc2db757381a3d87dfaed6949fffd7afaa0e25f3fd2a3bcd2fac520aa523ba;
  video (1,24,32,48,84) 5c0f495aef4534ba43084516eae0835f3971303b4fa1f2ae04589e673cae6cb5;
  audio 52374fc7a3026b0ccdf24dca1e5064cdeaf40316ad010baef510e1a0d472b49f.
- seeds 42, 43: made by the chain before each render: read `noise-s42/noise.json`, `noise-s43/noise.json`.

## Known so far
- gpu-check: blx04 has no NVIDIA GPU (note 22:22 PST 12-06).
- Maker: HyperFlow is Video Rebirth's adapter ("HyperFlow is Video Rebirth's 8-step LoRA for MiniMax-H3"), not NVIDIA's.
  NVIDIA's parts are the optional Sol-Attn sparse attention kernel (off by default) and the H200 GPUs the authors time
  on. The spec's "NVIDIA's step adapter" is wrong on this point.
- Card claims (vendor): two NVIDIA runs of one seed differ across GPU counts or attention backends at PSNR about 27 and
  34 dB ("only visibly similar"); Sol-Attn about 23 dB against dense; a fixed seed on one setup repeats at 43-50 dB;
  precision bf16 blocks, fp32 time embedders; example 124 frames, 1344x768. No comparison clips in the repo (README TODO).
- Published clips (step 2; fetched about 22:57 PST 12-06 from https://www.videorebirth.com/lp/hyperflow):
  8 showcase clips in `/home/smarton/fasth3/data/t1420/pub-clips/`, sha256 in `pub-clips.sha256`, figures in
  `pub-read/pub.json`, sheets `pub-read/sheet-cate*.png`. All 1344x768 24 fps web re-encodes, 243-328 frames; no prompt,
  seed, steps, hardware or start picture stated; none is the hedgehog. Camera moves or cuts in all: 4 have under 20%
  still area (no flicker number), the other 4 read 7.01, 3.58, 7.66, 4.07 on a "still" mask that holds for the first
  shot only: not a flicker reading. Whole-frame sharpness 48-226 (other scenes); ours on the hedgehog 80.8 and 80.0,
  TT Console 74.5: scale only, no verdict.
  Slips: the first note (23:03 PST) counted 5/3 instead of 4/4; the correction note right after names "23:07 PST" for it.
- Context rows by the frame-96 measures (10 s clips, so not like for like with a 4 s clip; no verdict):
  - our served HyperFlow 10 s seed 44 (`/home/smarton/chat-run/cb/b4/hf-s44.mp4`, as served 12-06, tree not known to me),
    first 107 frames, second encode: fur detail 8/24/96 = 2.01 / 1.46 / 2.87; fur flicker 1.12; luma against the start
    picture -4.4 / -4.4 / -7.2; static text 0.11, leaves 0.11.
  - TT Console 10 s seed 44 (`/home/smarton/chat-run/cb/b4/ttc-s44.mp4`): fur detail 2.45 / 2.13 / 2.43; fur flicker 0.89;
    luma -2.9 / -3.0 / -5.8; static text 0.18, leaves 0.16.

## Not known
- What an NVIDIA GPU makes of this request (no GPU here; the stand-in is the authors' code on CPU, fp32, dense).
- Until the seed-44 render ends: whether the authors' render is sharper or steadier than ours.

## Ledger
- blx04 change #7714: data folder `/home/smarton/fasth3/data/t1420` (undo `rm -rf` of it; ends 2026-12-20).
