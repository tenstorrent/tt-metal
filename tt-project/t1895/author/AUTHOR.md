# Task 1895: the authors' fp32 CPU reference renders (run 7405, helper; run 7447, helper)

**State of all six cases and how they were started: section 8 (run 7447).** Sections 5 to 7 are the plan of run
7405 and are kept as its record; where they differ, section 8 holds.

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
| `text1895a.sh noise SEED` or `text SCENE` | box (yyz2-d30u08) | start noise with our tree's noise call; text state with the text encoder on the box (run 7447) |
| `stage1895a.sh pull HOST NAME` | project host | what a box made (`made/noise-s46`, `made/text-ex2`, `made/text-ex5`) into `$D`, checked against the box's sha256 |
| `relay1895a.sh FROM "SCENE[:TO] ..."` | project host | waits for the text states on box FROM, pulls them, sends one to box TO |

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

## 8. Run 7447 (helper, 2026-12-14, times PST = UTC-8): all six cases on four boxes

Order (owner): renders off the project host, six clips in parallel on other boxes, venv and weights under
/mnt/raid/smarton, no credentials. Nothing of this rig runs on the project host any more (read 10:11: no
`ref1*.py`, `prep1895a` or noise process of ours; run 7405's prep job ended 143 when it was stopped at 08:47).

| Case | Box | Detached name | Render pid | CPUs | Threads | Started |
| --- | --- | --- | --- | --- | --- | --- |
| ex4 s45 | yyz2-c21u08 | ref-ex4-s45 (run 7405) | 3430289 | 8-31 | 24 | 08:47 |
| ex4 s46 | yyz2-d35u02 | ref-ex4-s46 | 304346 | 8-31 | 24 | 10:06 |
| ex2 s45 | yyz2-d30u08 | ref-ex2-s45 | 2353541 | 4-17 | 14 | 10:10 |
| ex2 s46 | yyz2-d30u08 | ref-ex2-s46 | 2355798 | 18-31 | 14 | 10:10 |
| ex5 s45 | yyz2-c31u02 | ref-ex5-s45b | 2426275 | 4-17 | 14 | 10:37 |
| ex5 s46 | yyz2-c31u02 | ref-ex5-s46b | 2426310 | 18-31 | 14 | 10:37 |

All at nice 19, folder `/mnt/raid/smarton/fasth3-t1895` on each box, render pid in `$T/ref-<scene>-s<seed>/pid`.
Launch lines (from the project root, `T=/mnt/raid/smarton/fasth3-t1895`):

- `tt-project/harness/bin/ttp detach --remote yyz2-d35u02 --dir $T/detach ref-ex4-s46 -- env CPUS=8-31 THREADS=24 bash $T/bin/chain1895a.sh ex4 46`
- `tt-project/harness/bin/ttp detach --remote yyz2-d30u08 --dir $T/detach ref-ex2-s45 -- env CPUS=4-17 THREADS=14 WAIT_MIN=90 bash $T/bin/chain1895a.sh ex2 45`
- `tt-project/harness/bin/ttp detach --remote yyz2-d30u08 --dir $T/detach ref-ex2-s46 -- env CPUS=18-31 THREADS=14 WAIT_MIN=90 bash $T/bin/chain1895a.sh ex2 46`
- `tt-project/harness/bin/ttp detach --remote yyz2-c31u02 --dir $T/detach ref-ex5-s45b -- env CPUS=4-17 THREADS=14 WAIT_MIN=30 bash $T/bin/chain1895a.sh ex5 45`
- `tt-project/harness/bin/ttp detach --remote yyz2-c31u02 --dir $T/detach ref-ex5-s46b -- env CPUS=18-31 THREADS=14 WAIT_MIN=30 bash $T/bin/chain1895a.sh ex5 46`

A stopped or failed render goes on after its last saved forward with the same line under a new detached name
(`ttp detach` refuses a name that already ran in that folder; the render folder does not depend on the name).
Ended check per render: `tt-project/harness/bin/ttp detach --check --host <box> --mirror
/home/smarton/fasth3/tt-metal/tt-project/state/runs/7447 /mnt/raid/smarton/fasth3-t1895/detach/<detached name>`
(ex4 s45: section 4's line with runs/7405). Status of a box: `bash tt-project/t1895/author/stage1895a.sh status <box>`.

### Rates and dates as read at 10:31 (PST)

- yyz2-c31u02: the fetch slowed from 32 MB/s to 2 to 5 MB/s after shard 4 (shard 5 at 3.1 of 5.3 GB at 10:31, shard 6
  is 1.0 GB). It ended 10:36 (26 GB, every file sha256 ok); set-up passed and both renders started 10:37.
- yyz2-d35u02 (ex4 s46): 116 s a block (blocks 4 to 8), 1.65 h a forward, 6 forwards in about 9.7 h: about 19:50 on
  12-14 plus the decode, if sulphur asks for no pause.
- yyz2-c21u08 (ex4 s45): 203 s a block at the box's load of 45 (blocks 32 to 36; 156 s a block over the first 24),
  forward 1 ends about 11:18 (2.5 h), all six between 22:30 on 12-14 and 01:30 on 12-15 plus the decode.
- yyz2-d30u08 (ex2 s45, s46): no block line yet. Both renders were in state T (stopped) at 10:30: the box's quiet
  step paused them for task 1899's timed device jobs (broker job 276 at 10:31), as planned; they go on when a job ends. Estimate at 14 threads: 2.75 h a forward
  (not measured), 16.5 h of run time, so about 03:00 on 12-15 plus the paused time. yyz2-c31u02: the same from its start.
- First whole pair: ex4, when ex4 s45 ends. All six: morning of 12-15; firm after the first 14-thread forward.

### Why these CPU sets

The boxes have 32 cores with two threads each (CPU n and n+32 share a core; root's storage daemon holds CPUs 1
and 2). Two renders of 24 threads on one box would share cores through the sibling threads: on yyz2-d26u08 that
layout ran at 4.9 h a forward against 2.2 h for one render alone on 24 cores. So a box with two renders gives each
14 whole cores (4-17 and 18-31, 14 threads, siblings left idle) and a box with one render keeps 8-31 with 24.
- yyz2-c21u08: no second render. Its load of 40 to 45 at 09:55 is ex4 s45 (about 20) plus check runs of the
  tt-project harness and Quad's suite (pytest and reliability.sh at nice 19, spread over all CPUs); the only free
  CPUs for a second render are the sibling threads of ex4 s45's cores.
- yyz2-d26u08: no render (unchanged from section 5: two renders of other tasks hold 40 threads).
- yyz2-d35u02 (sulphur times jobs there): one render only (`ONE=1`, load limit 20 in its env). Sulphur was told
  before the start (note e90fe51cf0f3ca89, 10:00): name, CPUs 8-31, nice 19, folder, and that we pause it on their
  word. Pause: `touch /mnt/raid/smarton/fasth3-t1895/stop` (it leaves at the end of the running forward, up to
  about 2.3 h; to free the box sooner stop render pid 304346, our own process, and relaunch later).
- yyz2-d30u08: the box's timing jobs stop and continue both renders by themselves: `broker-box/quiet.sh` takes any
  process of our account whose working folder lies under `/mnt/raid/smarton/fasth3-*` (ours: `$T/run`).
- yyz2-c31u02: started after `ttp lock --probe yyz2-c31u02` read free (10:02, 10:06, 10:11). It may go to repair by
  12-15: the saved forwards are `$T/ref-ex5-s4?/forward0N.pt`; copy them and `text-state.*` off the box first, then
  the same launch line on another staged box goes on from them.

### What was made where

- Seed 46 noise: on yyz2-d30u08 (10:01, `ttp lock --cpu yyz2-d30u08 -- ssh ... text1895a.sh noise 46`, task 1841's
  venv there, torch 2.14.0+cpu as on the project host), from the staged tree files at bd5ff4ccf50e with
  `noise1446.py`. Check first: seed 45 made the same way on that box gave every tensor hash of section 3
  (rows-video c7dde3354b3c..., rows-audio 63a343c5686e...). Pulled to `$D/noise-s46` (equal to the box).

| Seed 46 | sha256 |
| --- | --- |
| rows-video | b37fc92522a06d384bc64259fdf1a05ce90e687b8e4686510566f6b28dfd63c1 |
| rows-audio | 691cca40dc54fb099c0a3f5bb6ff53242c9862a370f192a1c915133827985ad8 |
| rows-condition | 458df31a35beaa90f915e1060f67112e424320e25094f579c5c86e84589930ea |
| video.pt | d56866360d9cf50d022121244fa86828dd6bcdaf1ee003aa661ba4157c457710 |
| condition.pt / condition2.pt | 47f4bb7134527fac... / d34264a7bb5f5e7a... |

- Text states of ex2 and ex5: on yyz2-d30u08 (detached `text-ex2` on CPUs 4-17 and `text-ex5` on 18-31, 14 threads,
  nice 19, 10:02 to 10:10; 205 s each after the hash checks). Weights read in place and checked first: parts and
  fl2va_bf16 against our lists, text encoder, tokenizer and processor against the project host's
  `/home/smarton/models/minimax-h3/SHA256SUMS` (36 files, staged as `bin/SHA256SUMS.h3-text`). ex2: sha256
  9e7b1c56ad3186614bab173b9c4807d56101ed3cea71a2151b6905b821a42268. ex5: sha256
  df0f2cc1e49fb11589eeffe421fcac275dd36f960b616eae5b4af60e3d381139. Copies: `$D/text-ex2`, `$D/text-ex5` (pulled by
  `relay1895a`, equal to the box); the stopped run's `text-ex2` folder is kept as `$D/text-ex2.before-pull-*`.
- ex5 inputs: `$D/in/ex5-*` from the frozen files (`TEXT=0 SEEDS= prep1895a.sh`, no model code): prompt
  efd49cd849ec1890... (equal to the cases file's sha256), ex5-first e66e4a0f0d3f1e08..., ex5-last 69e94d25f205b25c....

### Per box

- yyz2-d30u08 (ledger #10536): venv and source of task 1841 (`/mnt/raid/smarton/fasth3-t1841`), weights of the
  device lane (`/mnt/raid/smarton/fasth3-d30u08/models`), all read only in place; set-up passed 10:03.
- yyz2-d35u02 (ledger #10537): venv and source of task 1792 (`/mnt/raid/smarton/fasth3-t1792`), weights of the
  device lane (`/mnt/raid/smarton/fasth3-d35u02/models`), read only in place.
- yyz2-c31u02 (ledger #10538): task 1792's lane copy there is partial (3 vae shards and 2 of 6 fl2va_bf16 shards,
  all hash to our lists). So: venv built in `$T/venv` with uv (public PyPI and PyTorch CPU index, no token, torch
  2.14.0+cpu), authors' source and the small parts staged from the project host (`$T/src-flash`, `$T/parts`; the
  605 MB audio_vae too), the vae shards linked from the lane copy, fl2va_bf16 fetched into `$T/w` from the public
  URL of section 5 (detached `wfetch`; the two shards on the box copied first), each file checked against our list.
  A first pair of chains (`ref-ex5-s45`, `ref-ex5-s46`, 10:06) was ended by me at 10:09 before any render (they
  would have failed on the partial weights); the `b` names are the running ones.
- The boxes yyz2-d30u08 and yyz2-d35u02 carry the rig files of commit 74fea74d0fe7; yyz2-c31u02 the later ones
  (fetch lock, vae links). yyz2-c21u08 and yyz2-d26u08 were not restaged.

## 9. Run 7467 (2026-12-14, times PST): reads of 11:00-11:15 PST and dates

Lines are `forward 1: block N/50 ... at S s` of each render's run.log; a block line comes every 4 blocks.

| render | box, threads | start | last read | rate now | end by this rate (decode not counted) |
| --- | --- | --- | --- | --- | --- |
| ex4 s45 | yyz2-c21u08, 24 (CPUs 8-31), load 35-40 | 08:47 | block 48 at 8551 s (11:10:18) | 200 s a block (blocks 44-48) | 23:45 PST 12-14 to 01:10 PST 12-15 |
| ex4 s46 | none (was yyz2-d35u02, pid 304346, ended 10:41:12 by run 7447, by pid) | - | 12 of 50 blocks of forward 1, no forward saved | 116-155 s a block while it ran there | 9.7-13 h after its restart |
| ex2 s45 | yyz2-d30u08, 14 (CPUs 4-17) | 10:10 | block 8 at 3378 s (11:08:04) | 433 s a block (blocks 4-8) | 04:00 to 22:30 PST 12-15 |
| ex2 s46 | yyz2-d30u08, 14 (CPUs 18-31) | 10:10 | block 8 at 3375 s (11:08:03) | 433 s a block | 04:00 to 22:30 PST 12-15 |
| ex5 s45 | yyz2-c31u02, 14 (ref-ex5-s45b) | 10:37 | block 8 at 2095 s (11:14:07) | 207 s a block (blocks 4-8) | 04:00 to 13:00 PST 12-15 |
| ex5 s46 | yyz2-c31u02, 14 (ref-ex5-s46b) | 10:37 | block 8 at 2098 s (11:14:09) | 207 s a block | 04:00 to 13:00 PST 12-15 |

- The first block line (block 4) carries the set-up before forward 1 (ex5: 1268 s, ex2: 1646 s), so the rate is
  read between block lines only.
- yyz2-d30u08: both renders were in state R at nice 19 at 11:07 PST with 7:17 h of CPU time in 56:40 of wall clock
  (about 7.7 of 14 cores each): the box's quiet step pauses them for timed device jobs (task 1899's, then task
  1908's), which is why they do 433 s a block against 207 s for the same 14 threads on yyz2-c31u02. Their early
  date holds only if the pauses stop; the late one is the rate measured so far.
- ex4 s46: restart on yyz2-d35u02 waits for the serving project's 'timed part done' note (through the coordinator);
  the stop file `/mnt/raid/smarton/fasth3-t1895/stop` is still there (11:13 PST, load 6.3 of 64). Start line in
  NOTES.md. yyz2-d26u08 at 11:13 PST: load 42 (renders of other tasks), not used.
- First whole pair (ex4 s45 + s46): when the later of the two ends; with a restart of ex4 s46 by about 13:15 PST
  that is about 23:00 PST 12-14 to 02:15 PST 12-15, plus the decode.

## 10. Run 7498 (2026-12-14, times PST): ex4 s46 restarted, reads of 12:39 PST, the plan for the ex2 pair

- **ex4 seed 46 restarted 12:18:32 PST on yyz2-c21u08**, from the beginning (nothing was copied from yyz2-d35u02, whose stop
  file stays): `tt-project/harness/bin/ttp detach --remote yyz2-c21u08 --dir /mnt/raid/smarton/fasth3-t1895/detach
  ref-ex4-s46c -- env CPUS=0,3-7 THREADS=6 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex4 46` (render pid
  2961147, block loop from 12:20:11 PST). Six whole cores, not 24: no box had a free 24-core block (yyz2-d26u08: task 1841's
  render on 8-31, task 1870's on 0,3-7 and the sibling threads 35-55). `box-yyz2-c21u08.env` went to `MAXLOAD=32 ONE=0`
  (it was 20 and 1). Ledger entry 10612; undo: `ssh -o BatchMode=yes yyz2-c21u08 touch /mnt/raid/smarton/fasth3-t1895/stop`
  (pauses both renders there at their next forward boundary).
  Check: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check --host yyz2-c21u08 --mirror
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/7498 /mnt/raid/smarton/fasth3-t1895/detach/ref-ex4-s46c`
- **Cost to its neighbour**: ex4 s45 ran forward 2 at 140.7 s a block up to block 28 (ex4 s46 started during it) and
  blocks 28-32 at 178.6 s a block (one sample of four blocks, which spans ex4 s46's weight load).
- Reads at 12:39 PST (`progress.jsonl`, a line every 4 blocks):

  | case | box, threads | where | s a block | six forwards saved |
  | --- | --- | --- | --- | --- |
  | ex4 s45 | yyz2-c21u08, 24 | forward 2, block 32 | 140.7, then 178.6 | about 23:25 PST 12-14 at 178.6 |
  | ex4 s46 | yyz2-c21u08, 6 | forward 1, under block 4 | see the line below | see the line below |
  | ex5 s45 | yyz2-c31u02, 14 | forward 1, block 24 | 250.5 | about 07:45 PST 12-15 |
  | ex5 s46 | yyz2-c31u02, 14 | forward 1, block 28 | 255.4 | about 07:45 PST 12-15 |
  | ex2 s45 | yyz2-d30u08, 14 | forward 1, block 12 | 594 since the start, 938 on blocks 8-12 | 11:40 PST 12-16 to 16:10 PST 12-17 if left there |
  | ex2 s46 | yyz2-d30u08, 14 | forward 1, block 12 | the same | the same |

- **The ex2 pair is the slow one.** The quiet kit holds both renders in state T while a device job runs on yyz2-d30u08,
  and FastH3's device jobs (tasks 1891, 1908, 1909, 1912) have run back to back since 11:30 PST: 500 % CPU of 1400 since
  the start (paused about 64 % of the time); unpaused a block takes 411-433 s.
- **Plan for the ex2 pair** (no box has a quiet block now): when ex4 s45 ends on yyz2-c21u08 (about 23:25 PST 12-14), its
  cores 8-31 take both ex2 renders, 12 whole cores each (`CPUS=8-19 THREADS=12` and `CPUS=20-31 THREADS=12`):
  1. `bash tt-project/t1895/author/stage1895a.sh seed yyz2-c21u08 ex2` (the text state; noise-s45 and noise-s46 are there:
     check `ls $T/noise-s4?` first, else `stage1895a.sh base yyz2-c21u08`).
  2. If yyz2-d30u08 has `$T/ref-ex2-s4?/forward00.pt` by then: `touch $T/stop` there is NOT enough (it acts at the next
     forward boundary, hours away). Copy the saved forward and the folder's small state files (not run.log) through the
     project host into the same folder on yyz2-c21u08 (about 30 MB a forward), check sha256 on both ends, then start the
     chain there: the job resumes after the last saved forward. Then `touch $T/stop` on yyz2-d30u08 (ledger entry), so
     its copies leave at their next boundary; their later forwards are not used (same noise, same code: the render on
     yyz2-c21u08 is the one whose bytes are scored; say so in the receipt).
     If no forward is saved there yet, start from the beginning on yyz2-c21u08 and let yyz2-d30u08's copies run to their
     boundary, then stop them the same way.
  3. Start: `tt-project/harness/bin/ttp detach --remote yyz2-c21u08 --dir /mnt/raid/smarton/fasth3-t1895/detach
     ref-ex2-s45c -- env CPUS=8-19 THREADS=12 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex2 45`, and
     `ref-ex2-s46c` with `CPUS=20-31`. `MAXLOAD=32` holds (6 + 12 + 12).
  Other blocks that come free: yyz2-c31u02's two 14-core blocks when the ex5 pair ends (about 07:45 PST 12-15; the 12:10
  PST order said nothing new there beyond what runs: ask before using them), yyz2-d26u08's 8-31 when task 1841's render
  ends, yyz2-d35u02 only after the coordinator relays the serving project's word.
- Nothing of ours ran on the project host: pid 3395754 there is the harness's ssh control connection to yyz2-d30u08.

## 11. Run 7526 (2026-12-14, times PST): yyz2-d30u08 power-cycled 14:12, the ex2 pair started again

yyz2-d30u08's broker power-cycled the box at 14:12:37 PST (its recovery ladder; Quad owns the recovery). Reads of
14:24-14:40 PST:

| case | box, CPUs, threads | state | where | rate |
| --- | --- | --- | --- | --- |
| ex4 s45 | yyz2-c21u08, 8-31, 24 | runs (pid 3430289) | forward 3 block 28/50 at 14:36 | 147 s a block (178 over the last 4) |
| ex4 s46 | yyz2-c21u08, 0,3-7, 6 | runs (pid 2961147) | forward 1 block 12/50 at 14:07 | 539 s a block |
| ex5 s45 | yyz2-c31u02, 14 | runs (pid 2426275) | forward 1 block 48/50 at 14:28 | 287 s a block |
| ex5 s46 | yyz2-c31u02, 14 | runs (pid 2426310) | forward 1 block 48/50 at 14:26 | 284 s a block |
| ex2 s45 | yyz2-d30u08 | dead (old pid 2353541) | was forward 1 block 20/50 at 14:06; nothing saved | 704 s a block over 10:10-14:06 |
| ex2 s46 | yyz2-d30u08 | dead (old pid 2355798) | the same | the same |

Restart 14:30 PST on yyz2-d30u08 (load 6 after the boot, 295 GB free, no stop or HOLD file, `ttp occupancy` free):

    ttp detach --remote yyz2-d30u08 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex2-s45r -- \
      env CPUS=4-17 THREADS=14 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex2 45     # render pid 123752
    ... ref-ex2-s46r -- env CPUS=18-31 THREADS=14 ... chain1895a.sh ex2 46                      # render pid 123853

Both showed the recipe line at 14:30:32 PST and were in state T from 14:30:41 PST: the quiet kit's pause for broker job
356 (task 1891), seen in `/mnt/raid/smarton/fasth3-d30u08/quiet/pause.log`. That is the kit working, not a fault.
The old run's log lines stay in each `run.log` above the new start. `probe1895.sh` now lists the two new detach names.
yyz2-d26u08 was not used: load 42, its cores held by the renders of tasks 1841 and 1870.

## 12. Run 7543 (2026-12-14, times PST): reads of 15:50, ex4 s45 slowed by task 1917's run, yyz2-d35u02 prepared

- All six renders alive at 15:48-15:52 (table in ../NOTES.md, "State at 15:55 PST"). Nothing started, stopped or moved.
- yyz2-c21u08: CPU n and n+32 are the two threads of one core. Task 1917's `ref1917.py` (pid 3704104) is pinned to
  CPUs 40-63 since about 15:14, so ex4 s45 on CPUs 8-31 went from 182 to 285 s a block. ex4 s46 (CPUs 0,3-7) is not
  touched by it (298 s a block as before).
- New dates: ex4 s45 00:15-04:30 12-15; ex4 s46 09:00-14:45 12-15; ex5 pair 10:00-11:30 12-15; ex2 pair and all six
  16:00-17:30 12-15 with yyz2-d35u02 from about 18:00 12-14, else 01:00-06:00 12-16.
- yyz2-d35u02 for the ex2 pair (coordinator, 14:50 and 15:46): only after the serving project's timed-part-done
  note; at most 28 cores; `box-yyz2-d35u02.env` now has `MAXLOAD=45 ONE=0 FETCH=0` (with `ONE=0` a start is refused
  only when a render of ours is pinned to one of its `CPUS`). The box holds ex4 files only: `stage1895a.sh base` and
  `seed yyz2-d35u02 ex2` come first (text state 56 MB, under the 200 MB copy limit). Our `stop` file there stays
  until then.
- `../probe1895.sh`: rc 4 of `ttp detach --check` (failed or gone) wakes the task as well as rc 0.

## 13. Run 7653 (12-15): first author clip, the core swap for ex4 s46, the calibration watch

- ex4 s45 (yyz2-c21u08, 24 threads): forwards 149, 131, 154, 228, 232, 234 min; decode of the video latents 69 min;
  243 frames, `authors-export.mp4` (1153924 bytes), DONE at 04:46 PST 12-15. The box has no /usr/bin/ffmpeg: the frames and
  the authors' export are the record, as AUTHOR-TOOL-PIN-v2.json names them.
- `swap1895a.sh` (on the box in `$T/bin/`): launch
  `tt-project/harness/bin/ttp detach --remote yyz2-c21u08 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex4-s46d -- bash /mnt/raid/smarton/fasth3-t1895/bin/swap1895a.sh`.
  It never ends a render inside a forward that is past block 30: it writes the rig's own non-empty stop file and waits.
- `calib1895a.sh`: see NOTES.md, section of run 7653. The copy of R keeps the render's folder as it is; R's path for
  `calib` and `case` is `yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1895/author/<case>/R/{frames,authors-export.mp4}`
  for all six, so the calibration receipts and the case rows name the same files.
- Paces read 04:57 PST: ex5 pair about 305-312 s a block (was 249; yyz2-c31u02's load 47), ex2 pair 246-248 s a block.
