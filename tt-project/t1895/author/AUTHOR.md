# Task 1895: the authors' fp32 CPU reference renders (run 7405, helper)

Written 2026-12-14, times UTC. One reference clip per cohort case: the authors' HyperFlow Flash code (source
dc67ea77), float32 on host CPUs, dense attention, fl2va_bf16 weights, 243 frames at 1344x768, 6 forwards, first +
last picture, no voice. Render script: `tt-project/t1517/ref1517.py flash` with `--image` and `--last-image` (the
script of task 1792's `fl` case). It saves `forwardNN.pt` after each forward (written as .tmp, then renamed) and a
rerun of the same launch line goes on after the last saved one.

`D=/home/smarton/fasth3/data/t1895-author` (project host), `T=/mnt/raid/smarton/fasth3-t1895` (both boxes).

## 1. Files of this rig (tt-project/t1895/author/)

| File | Where it runs | What |
| --- | --- | --- |
| `prep1895a.sh` | project host | prompt files and picture copies, tree files at bd5ff4ccf50e, noise per seed, text state per scene; sends each text state (`SEND=scene:host`) |
| `stage1895a.sh base HOST` | project host | bin/, in/, noise-s*/, box.env and MANIFEST.sha256 to `$T` (rsync, no --delete) |
| `stage1895a.sh seed HOST SCENE` | project host | the scene's text state to `$T/seed/SCENE/` and `$T/SEED-SCENE.sha256` |
| `stage1895a.sh status HOST` | project host | load, saved forwards, DONE, exit code, last log line |
| `chain1895a.sh fetch` or `SCENE SEED` | box | weights fetch (d26u08 only), waits up to 3 h for the staged text state, then the job |
| `job1895a.sh SCENE SEED` | box | hash checks (once, `setup.ok`), CPU, load and memory checks, the render line |
| `box-<host>.env` | box, as `$T/box.env` | the box's venv, source, parts and weights paths, load limit |

Checks in `job1895a.sh` before a render starts: staged files against MANIFEST.sha256, source commit file reads
dc67ea77, MiniMax-H3 parts and fl2va_bf16 against our lists (`tt-project/t1446/bean/SHA256SUMS.*`, int8 line left
out), text state and noise against their sha256 files, no other `ref1*.py` python of ours on the asked CPUs (on
yyz2-c21u08: none at all), 1-minute load at most 20 (yyz2-c21u08 only), 200 GB of memory available, THREADS at most
24. No chip guard runs beside it (task 1792's guard is not used); it touches no device.
Pause: `touch $T/stop` (the render leaves between two forwards, exit 75; an empty stop file also blocks a start).

## 2. Inputs made on the project host (16:27 UTC)

- Prompts: `$D/in/<scene>-prompt.txt`, written from the frozen `cases1895.json`; sha256 equal to the file's own
  `sha256` field: ex4 f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085, ex2
  9add9ef79edb2e915ef8bf5140776c030e84875ea4f8a1a877517afcf13c4364.
- Pictures (copies of the frozen frames): ex4-first fa775f75695ceac3..., ex4-last b7ceefb82f790081..., ex2-first
  b4c94e901edf2b22..., ex2-last 1fcb70131aafb5e7... (full values: `$D/INPUTS.sha256`).
- Tree files of the noise call: `$D/tree-bd5ff4ccf50e/` from commit bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae (the
  cohort's `retained_commit` in `tt-project/t1895/MANIFEST.json`).
- Text state per scene (does not depend on the seed): `$D/text-<scene>/text-state.pt`, 4 threads through
  `fasth3-cpu`. ex4: made 16:41:00 UTC, 788 s (70 s to load the encoder), sha256
  33ae6974c92e0b78273ae954c6773404b1cd92a9c680796698d74b599885d015. ex2: see section 6.

## 3. Noise per seed (the same files serve ex4, ex2 and ex5 of that seed)

`noise1446.py --seed 45 --num-frames 243 --height 768 --width 1344 --keyframes 2`, files in `$D/noise-s45/`.
The hash is sha256 over the float32 bytes of the rows, the same way the device driver's `_save_noise` hashes them
(`noise_sha256.video`, `noise_sha256.audio` of a clip's sidecar).

| Seed 45 | shape | sha256 |
| --- | --- | --- |
| rows-video (compare with the sidecar's `video`) | 72576 x 96 | c7dde3354b3cd9e030eafe8cb0a6d830bbb127765a726f79ec7d8c5e14a1d265 |
| rows-audio (compare with the sidecar's `audio`) | 810 x 32 | 63a343c5686eec86c1779da8e4c650d4c09fbab71bfa38695d88467d4ecdcbe7 |
| rows-condition (both pictures) | 2016 x 96 | 39dc8090f849ca860ef4560ca7ad6c9ce46679e4963f70fc2502d16e4cc989d1 |
| video.pt (authors' layout) | 1 x 24 x 72 x 48 x 84 | b1998f6fcd2c1b3d81e5b58757102131eb91ac746e7790788662e0035006d15f |
| condition.pt / condition2.pt | 1 x 24 x 1 x 48 x 84 | aacab086aa1fa8ab... / 635c2571c542e5bb... |
| rows condition + video + audio together | | 1b217a369fa227031f85de5729eb83b294ed2042d3db72f4886ca10d50ed35bb |

Seed 46: not made yet (section 7). The device clips of this cohort
(`t1895<scene>-served-<scene>s-n243-f6-e-s<seed>-d5`) had no sidecar to compare with at 16:30 UTC.

## 4. yyz2-c21u08 (ledger entry #10480)

- Exists, read only, in place: venv `/mnt/raid/smarton/fasth3-t1792/venv`, source
  `/mnt/raid/smarton/fasth3-t1792/src-flash/repo/src` (commit file reads dc67ea77), MiniMax-H3 parts
  `/mnt/raid/smarton/fasth3-c21u08/models/minimax-h3`, weights `/mnt/raid/smarton/fasth3-c21u08/models/flash/fl2va_bf16`.
- sha256 done 16:33 UTC at nice 19 (`$T/precheck.log`): MiniMax-H3 parts ok, fl2va_bf16 (9 files) ok. The job
  repeats both in its set-up.
- Staged 16:30 UTC: 19 files, 31 MB, "box copy matches the manifest". No weights copied (46 G free on /mnt/raid).
- Job: ex4 seed 45. Launched 16:30:55 UTC from the project root:
  `tt-project/harness/bin/ttp detach --remote yyz2-c21u08 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex4-s45
  -- env CPUS=8-31 THREADS=24 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex4 45`
  (detach pid 3859859). CPUs 8-31, 24 threads, nice 19. The chain waits for the ex4 text state, then starts.
- Ended check:
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check --host yyz2-c21u08 --mirror
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/7405 /mnt/raid/smarton/fasth3-t1895/detach/ref-ex4-s45`
- State: `$T/ref-ex4-s45/forward00.pt` to `forward05.pt`, `run.log`, `progress.jsonl` (a line every 4 blocks).
  Final clip: `$T/ref-ex4-s45/authors-export.mp4`, with `final-latents.pt`, `final-audio-latents.pt`, `frames/`,
  `record.json`, `DONE`. Good end: `DONE` exists and `$T/chain-ex4-s45.rc` holds 0 (75: paused).

## 5. yyz2-d26u08 (ledger entry #10481)

- Exists, read only: venv `/home/smarton/fasth3-t1841/venv`, source `/home/smarton/fasth3-t1841/src-flash/repo/src`
  (commit file reads dc67ea77), MiniMax-H3 parts `/home/smarton/fasth3-t1841/lane/models/minimax-h3`.
- Staged 16:30 UTC into `/mnt/raid/smarton/fasth3-t1895` (ours to write, 759 G free): 19 files, matches the manifest.
- Weights fetch, launched 16:30:54 UTC:
  `tt-project/harness/bin/ttp detach --remote yyz2-d26u08 --dir /mnt/raid/smarton/fasth3-t1895/detach wfetch --
  bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh fetch` (detach pid 738892): public Hugging Face URL at
  revision 6834923e, no token, curl at nice 19, idle io, 50 MB/s, each file checked against our list, into
  `$T/w/fl2va_bf16`. Good end: `$T/weights.ok` exists and `$T/fetch.rc` holds 0. Check:
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check --host yyz2-d26u08 --mirror
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/7405 /mnt/raid/smarton/fasth3-t1895/detach/wfetch`
- **No render was started here.** CPUs at 16:28 UTC: task 1841's render (pid 2620952) is pinned to 8-31, task
  1870's (pid 3966564) to 0,3-7,32,35-55. Left over: 1,2,33,34 (root's wekanode runs at 99 % on CPUs 1 and 2) and
  56-63 (the second threads of cores 24-31, which task 1841's render uses: `cpu24` siblings read 24,56). A render
  there would slow task 1841's render or the storage daemon. Memory was fine (381 GB available).
  Task 1841's render was at forward 2, block 40 of 50, about 4.9 h per forward: CPUs 8-31 come free in about 20 h.
- To start ex2 seed 45 here once CPUs 8-31 are free of our renders (the job checks it and stops with exit 7
  otherwise; `WAIT_MIN=<minutes>` makes it wait instead, one look a minute):
  `tt-project/harness/bin/ttp detach --remote yyz2-d26u08 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex2-s45
  -- env CPUS=8-31 THREADS=24 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex2 45`

## 6. State at hand-back

Read at 16:42 UTC.

- **ex4 seed 45 (yyz2-c21u08): armed, the render itself had not started.** The chain `ref-ex4-s45` runs there and
  looks once a minute for the ex4 text state. The text state exists on the project host (16:41:00) and its 53 MB
  copy waits for the shared copy lane: `ttp copy --status` read "bulk turn: holds: FastH3 pid 4138033 (3044 MB) ...
  about 19 min left; waits: FastH3 pid 281622 (53 MB) since 16:41 UTC" (17 min left at 16:44). Expected: copy at about 17:02 UTC, render
  line in `$T/detach/ref-ex4-s45.log` ("render: float32, 6 forwards, ...") within 2 minutes after it.
  The job's set-up already ran on the box (a direct call at 16:38, which stopped at the missing text state):
  `$T/setup.ok` is written, `hash-h3.log` and `hash-flash.log` are empty (both lists pass), model links in place.
  The start can still be refused by the job: 1-minute load over 20 (it read 10.3 at 16:40), under 200 GB of memory
  (509 GB at 16:23), or another render of ours on the box. Then `$T/chain-ex4-s45.rc` holds 7 or 6: launch the
  same line of section 4 again.
- **ex2 seed 45: not started** (no free CPUs on yyz2-d26u08, one render only on yyz2-c21u08). Its text state is
  made by the same prep job after the ex4 copy (about 13 min) and sent to yyz2-d26u08 (`SEND=ex2:yyz2-d26u08`).
- Prep job on the project host: detach name `prep1895a`, run 7405; check
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/7405/prep1895a.rc`; log beside it (`prep1895a.log`, ends
  with PREP-DONE).
- Weights fetch on yyz2-d26u08: ended 16:43:20 UTC with 0: 9 files, 26 G, each "sha256 ok" against our list,
  `$T/weights.ok` written, `$T/fetch.rc` and `$T/detach/wfetch.rc` hold 0. The job's own set-up (parts and weights
  hash once more, links) has not run on this box yet.
- No forward was measured.
- Left: see the ex4 render start (`bash tt-project/t1895/author/stage1895a.sh status yyz2-c21u08`); start ex2
  seed 45 (section 5) when CPUs allow; section 7 for the other four; compare section 3's hashes with the device
  sidecars' `noise_sha256` once a clip of the cohort exists.
- New folder on the project host: `/home/smarton/fasth3/data/t1895-author` (inputs, tree files, noise, text
  states, stage copies; no ledger entry was made for it).

## 7. The other four cases (ex5 s45, ex4 s46, ex2 s46, ex5 s46)

From the project root, in this order:

1. Inputs, noise of seed 46 and the ex5 text state (what exists is skipped; one process, 4 threads):
   `tt-project/harness/bin/ttp detach --step none --cores 4 --mem-gb 150 prep1895b -- env SCENES="ex4 ex2 ex5"
   SEEDS="45 46" bash tt-project/t1895/author/prep1895a.sh`
   Then read the seed 46 hashes from `$D/noise-s46/noise.json` (`tensors.rows-video.sha256`, `rows-audio`).
2. Stage again per box (adds ex5 inputs and noise-s46; nothing on the box is deleted), then the text states:
   `bash tt-project/t1895/author/stage1895a.sh base <host>` and
   `bash tt-project/t1895/author/stage1895a.sh seed <host> <scene>` for each scene that box will render.
3. One launch per case, `<scene>` in ex4 ex2 ex5 and `<seed>` in 45 46:
   `tt-project/harness/bin/ttp detach --remote <host> --dir /mnt/raid/smarton/fasth3-t1895/detach
   ref-<scene>-s<seed> -- env CPUS=8-31 THREADS=24 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh <scene> <seed>`
   - yyz2-c21u08: one render at a time (the job stops with exit 7 while another of ours runs, or when the 1-minute
     load is over 20). Add `WAIT_MIN=1500` after `env` to queue the next case behind the running one.
   - yyz2-d26u08: only on CPUs no other `ref1*.py` of ours is pinned to (the job checks this for the CPUS it is
     given), 200 GB of memory available.
4. Check: `bash tt-project/t1895/author/stage1895a.sh status <host>`.

Expected time (from earlier renders, not measured here): task 1792's 107-frame first + last render took about 33 min
per forward on yyz2-c21u08 with these CPUs; task 1841's 243-frame render takes about 4.9 h per forward on
yyz2-d26u08 beside another render. 243 frames have 2.25 times the rows of 107.
