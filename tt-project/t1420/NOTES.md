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
- The faster route (ordered by the coordinator 23:35 PST 12-06, tightened 00:02 PST 12-07): see "Exabox arm" below.
- Memory: the render holds about 140 GB; the runner ends itself (exit 75) under 60 GB available; forwards on disk
  (`forwardNN.pt`) are replayed on a relaunch of the same chain under a new detach name (`chain1420d`).

## Exabox arm (run 5130, 12-07)
- Order: the exabox render is the one that counts; only nodes bh-glx-120-a07u02 and bh-glx-120-a07u08; plain sbatch through
  the toolkit; never preempt; seed 44 first, 42 and 43 only after seed 44's rate is known; post `ROWS hyperflow-cpu timing`
  after forward 1. The blx04 render is never stopped.
- State at 00:17 PST 12-07 (sinfo): both named nodes are DOWN+DRAIN ("dc-team-assignment-keep-drained : Not responding",
  since 12-03 02:29) and sit in partition bh_rev_c_sp4_A2A9. Nothing can be submitted to them. I asked the coordinator
  (high notify, 00:1x PST) which node to use; my pick: bh-glx-110-a08u14 (partition bh_110a_sc16, limit 6 h, idle, on our
  CPU-scoring list FH_SCORE_OK). No answer yet when this was written. The order says "No other node or partition", so
  nothing was submitted elsewhere.
- State at 00:30 PST 12-07: staging ended 00:26 PST with rc 0 (manifest ok, 50 files; `venv.rc` 0; the adapter file is in
  /data/smarton/fasth3/models/lightx2v-h3-turbo/; the login node's fh-submit.sh is the `--ref-render` one, sha256
  1a4b41124adf8643; 1.2 G; exabox ledger #7730). Both named nodes still drained; bh-glx-110-a08u14 idle. No Slurm job of
  this task was ever submitted. Run 5130 handed off `blocked` with the node question (pick: bh-glx-110-a08u14).
  For bh-glx-110-a08u14: `exabox/part` = bh_110a_sc16, `exabox/minutes` = 330 (the partition's limit is 6 h).
  Seeds 42 and 43 are not staged yet: `exabox/stage1420.sh 42` (it copies `noise-s42/`; the text state is the same
  request's, so copy `ref-s44/text-state.pt` to `ref-s42/` on exabox first or let the job run the text encoder there:
  the text encoder files are not linked into `model/`, so the copy is the way).
- Toolkit: `fh-submit.sh --ref-render` (cpu jobs up to 480 min, name ref-*, at most 2 nodes; commit 6e2387f6a877, test
  `tt-project/exabox/test_refrender_time.sh`). Without it the toolkit refuses cpu jobs over 30 min.
- Staged on the login node by `exabox/stage1420.sh 44` (log `tt-project/state/runs/5130/stage1420.log`): under
  /data/smarton/fasth3/t1420: `src-hyperflow/repo` (commit in `src-hyperflow.commit`), `bin/` (runner, job scripts,
  package list, blx04's SHA256SUMS of the H3 model), `in/` (prompt, start picture), `noise-s44/`, `ref-s44/text-state.pt`
  (the text conditioning made on blx04: no text encoder run there), `model/` (links to the shared
  /data/smarton/fasth3/models/minimax-h3 plus modular_model_index.json), `venv/` (uv, python 3.10, the 51 packages of
  blx04's venv-ref; `venv.rc` 0 when built). MANIFEST.sha256 is checked on arrival. The link is slow (about 0.1 MB/s seen).
- Jobs: `exabox/precheck-job.sh` (CPUs, memory, python, HF route, sha256 of every H3 file the render reads and of the
  adapter, a --dry of the runner; prints PRECHECK PASS), `exabox/render-job.sh` (threads = physical cores, refuses under
  170 GB available, `--block-progress 4`), submitted by `exabox/sub1420.sh precheck | render SEED` (node from `exabox/node`,
  which must be a line of `exabox/nodes-allowed`; minutes from `exabox/minutes`, default 300; partition from `exabox/part`
  if set). State on exabox: `bash /data/smarton/fasth3/t1420/bin/status1420.sh 44 [JOBID]`.
- Chain: `ttp detach exa1420 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1420/exa1420.sh 44`. It syncs the
  small files, checks the venv, runs the pre-check once per node, then render pieces until DONE, posts the timing notes
  (projected from block rows, measured after forward 1), fetches the frames to
  `/home/smarton/fasth3/data/t1420/ref-exabox-s44/` and runs post1420.sh beside the device twins into
  `/home/smarton/fasth3/data/t1420/post-exabox-s44/`. Runtime state: `/home/smarton/fasth3/data/t1420/exabox-state/`
  (chain.state, JOBS.txt, precheck-<node>.pass); logs `/home/smarton/fasth3/data/t1420/exa1420.log`, `exa1420-chain.log`.
- To start once a node is named: put its name in `exabox/nodes-allowed` and `exabox/node` (and `exabox/part`,
  `exabox/minutes` if the partition's limit is under 300 min), commit them with tp-commit, launch the chain.

## Exabox arm, run 5139 (00:55-01:15 PST 12-07): no listed node is usable, nothing submitted
Order (coordinator update 00:50 PST 12-07): one idle, undrained node of partition bh_wan_machines from
bh-glx-120-{a06,a08,a09,b02,b03,b04,b05}u{02,08}; not a07u02/a07u08, not b03u02; b04u08 is task 1417's. Before the first
sbatch read `ttp said exabox nodes --all-projects`; pre-check, staging batch, render with `--ref-render`; step aside for a
waiting job before each forward.
- `ttp said exabox nodes --all-projects` (00:5x PST): five user messages (ids 1108, 1050, 1042, 1027, 1014); none names
  nodes or partitions that leave a listed node out.
- Node read 00:56-00:57 PST and again 01:10 PST (sinfo, squeue over the shared connection): bh_wan_machines holds 8
  nodes, all drained: b03u02, b04u02, b04u08, b05u08 (reason "slurm 25.05 upgrade"), b02u02 (diim-913-bus-bar), b02u08
  (diim-963-bus-bar), b05u02 (diim-1207-smarton-bus-bar), b03u08 (system-lid-closing-hritwik). a06u02, a06u08, a07u02,
  a07u08, a08u02, a08u08, a09u02, a09u08 are in partition bh_rev_c_sp4_A2A9 now, all drained
  (dc-team-assignment-keep-drained, firmware update). The partition's time limit is `infinite` (a render piece gets 480 min).
- So no Slurm job of this task was submitted in this run (none to record). Note posted 00:58 PST and a high notify to the
  coordinator: wait for a listed node, or name one outside the list. Idle outside the list at 00:57 PST:
  bh-glx-110-a09u20 and bh-glx-110-a08u20 (partition bh_110a_sc16, 6 h limit; the toolkit has a09u20 as a fallback node).
  The cpu_only nodes have about 32 GB (the render holds about 141 GB). No answer by 01:14 PST.
- Read 01:12 PST (the toolkit's own read-only `fh-submit.sh --check --mode cpu --ref-render`): neither of the two can
  carry the render. bh-glx-110-a09u20: "only 60 G of free host memory (need 64 G)", and the render needs 170 GB
  available. bh-glx-110-a08u20: allocated to another job now, and not cleared by a stage job of ours. So the pick of
  the 00:58 PST notify (bh-glx-110-a09u20) is withdrawn: the exabox arm waits for a listed node to leave drain.
- Pending in bh_wan_machines at 01:10 PST: sosborne magi2-pr (2 jobs, no node named, "ReqNodeNotAvail, May be reserved
  for other job"), nwoodall klein-w4-canvasdeep (held by its user), smarton-t14977 for b04u08, smarton t14835-tray3/4_alone
  for b05u08, ci-provisioner fabric-health jobs for b05u08, b02u02, b02u08. When a node leaves drain these go first.
- The toolkit's own rules for a node (`tt-project/exabox/remote/fh-submit.sh`, `usable`): keep-off list (a08u02, b02u02,
  b02u08, b03u02, a07u08), held (a06u02, a08u08); a node of its FH_STAGED list (a09u08, a06u08, a09u02, b05u08, b04u08,
  b05u02, ...) takes a job of ours only with `/data/smarton/fasth3/nodes/<node>.ok` (on exabox today: a06u08 only) or, for a
  cpu job, when it is on FH_SCORE_OK (a09u08). b03u08 and b04u02 are on none of these lists: the toolkit takes a cpu job
  there once the node is idle and its last fabric health check passed. `.ok` and `.fit` files are written only by the
  toolkit's own node-check and stage jobs: nothing of task 1420 writes them. `exabox/pick1420.sh` asks the toolkit
  (`fh-submit.sh --check`, read-only) and picks only a node it calls usable now.

Scripts made ready in this run (none has run on exabox yet; self-tests on blx04 only):
- `ref1420.py --yield-cmd CMD`: before each forward a process computes after its first, CMD is run; exit 0 = a job of
  another tenant waits: the run ends with exit 75, every forward so far on disk. A job always computes one forward, so a
  queue that never empties cannot stall the render. The blx04 render of seed 44 loaded the file before this edit and runs
  without the option; without the option the code path is unchanged.
- `exabox/yield1420.sh NODE` (read-only; squeue, sinfo): exit 0 and `job <id> of <user> (<name>, <reason>)` when a job
  that is not FastH3's (name not `smarton-fasth3-*`) waits for the node: it names the node, or names none and sits in one
  of the node's partitions with reason Resources, Priority or "ReqNodeNotAvail, May be reserved..."; held jobs and jobs
  waiting on drained nodes do not count. Exit 0 too when the node is draining or in maintenance. 1 none, 2 queue unreadable
  (the render goes on). Self-test: `YIELD_SQ=<rows file> YIELD_PARTS=<list> [YIELD_STATE=draining] exabox/yield1420.sh NODE`;
  12 made-up and real rows of 01:10 PST gave the expected exits.
- `exabox/seccheck-job.sh`: the charter's seconds-long CPU-only pre-check (node answers, CPUs, memory, hugepages; fails
  with 0 free hugepages or under 170 GB available). `exabox/precheck-job.sh`: the staging batch (python, weights sha256,
  dry run), now also runs the yield check from the render's own environment and fails when the queue cannot be read.
- `exabox/render-job.sh`: passes `--yield-cmd`; logs one yield check at its start (not acted on: Slurm has just given the
  node to this job). `exabox/sub1420.sh seccheck | precheck | render SEED`: partition bh_wan_machines unless
  `exabox/part` says otherwise; node state must be idle, mixed or allocated in that partition; render time = min(480,
  the partition's limit). `exabox/nodes-allowed`: b03u08, b04u02, a06u08, a09u08, b05u08, b05u02, a09u02 (order of preference).
- `exabox/pick1420.sh [--dry]` picks the node into `/home/smarton/fasth3/data/t1420/exabox-state/node`;
  `start1420.sh [SEED]` = pick + `ttp detach exa1420 --idle-ok "waits on exabox Slurm jobs" -- bash exa1420.sh SEED`;
  `exa1420.sh`: seccheck job, node healthy, staging batch, node healthy, then up to 12 render pieces; a piece that
  stepped aside (job rc 75) is queued again five minutes later; notes `ROWS hyperflow-cpu timing exabox (projected |
  measured)`. `probe1420.sh`: the wait probe (below).
- blx04 at 01:10 PST: render pid 1301453 alive, forward 1 running since 23:30 PST 12-06 (100 min), no forward file yet,
  so no measured rate. The chain `chain1420c` (files in `tt-project/state/runs/5119/`) posts `ROWS ref-s44 projected`
  when a forward ends.

## Device twins of seed 44 (task 1419, read only; coordinator 00:02 PST 12-07)
- S, as served: `/home/smarton/fasth3/data/t1419/out/hfs/hfs-ex4s-n107-f8-a-s44.{yuv,json,rows.npy,aud.npy}` (blx04 job 450);
  O, speed defaults off: `/home/smarton/fasth3/data/t1419/out/hfo/hfo-ex4s-n107-f8-a-s44.*` (job 449). Tree 3170ed33b257.
  Raw x264 crf 17 exports: `/home/smarton/fasth3/data/t1419/post/clips/<name>-raw.mp4`. Seeds 42 and 43 beside them.
- Compared with the reference run, from the twins' json (00:25 PST 12-07): prompt sha256 f5588a0c87f7 (1215 chars) equal;
  start picture file bytes equal (sha256 fa775f75695ceac3 for both paths; the json's own picture hash 8329736bfdb8ab30 is
  of another form); adapter weights sha256 9297f450.. equal; start noise video rows 291b63a011ae4d3c and audio
  52374fc7a3026b0c equal; 8 forwards, 107 frames, 1344x768; video and audio sigma grids equal at all 9 points to the
  authors' grid after its shift (12 video, 3 audio: 1, 0.99391, 0.98429, 0.96606, 0.92308, 0.83494, 0.69685, 0.46875, 0;
  audio 1, 0.97608, 0.93998, 0.8768, 0.75, 0.55843, 0.36495, 0.18072, 0); keyframe noise level 0.999 on both sides
  (diffusers `keyframe_noise_aug`).
- Not compared: the condition (keyframe) noise rows. The twins' json records only the video and audio noise sha256.
  The reference loads the tree's own condition draw (tree 74d30a3909cd, rows sha256 d38d8f9668b903f9); the twins ran tree
  3170ed33b257. The three draws come from one generator in order condition, video, audio, so equal video and audio draws
  make an equal condition draw likely, but that is an inference, not a comparison.
- S and O differ in: matmul fidelity (S HiFi2 for qkv and ff1, O HiFi4 everywhere), step cache, AdaLN precompute, prompt
  reuse, VAE decoder fidelity (see `arm_env` in the json). Both ran dense attention on all 8 forwards (pattern dddddddd).

## Next step (exact)
Wait probe: `/home/smarton/fasth3/tt-metal/tt-project/t1420/probe1420.sh` (exit 0 with the reason: the blx04 render of
seed 44 done, or ended without DONE, or a listed exabox node idle and usable; exit 1 until then).
1. Probe line "exabox node free": inside a worker run, `bash tt-project/t1420/start1420.sh 44`; hand off `waiting` on the
   retry_when that `ttp detach` prints. If the coordinator names a node outside `exabox/nodes-allowed`: add it as the
   first line of that file with the coordinator's words, set `exabox/part` if it is not in bh_wan_machines (the toolkit
   maps its fallback nodes itself), then the same command. The chain posts the timing notes and fetches the frames.
2. Probe line "blx04 render done": `chain1420c` runs `post1420.sh 44` by itself into
   `/home/smarton/fasth3/data/t1420/post-s44/`. Pair with the twins:
   `DIRECT=1 OUT=/home/smarton/fasth3/data/t1420/pairs-s44 tt-project/t1420/post1420.sh 44 hfs-s44=<S raw.mp4> hfo-s44=<O raw.mp4>`.
   Probe line "ended without DONE" or "process gone": read the last 20 lines of `ref-s44/run.log` and of
   `tt-project/state/runs/5119/chain1420c.log`, and its first error line, before naming a cause; a restart replays the
   forwards on disk (`chain1420.sh`, `--resumable`).
3. Check in the reference's `run.log`: the `noise ...: the tree's ... equal` lines, the `chunked attention:` line and the
   timesteps of each forward (they must be 1000 x the shifted video grid above).
4. Look at the stacked videos and the 2x crops before any number is quoted (P4 of RULE-1420.txt), then judge P1-P3 and
   post `ROWS ref-s44 ...` with paths. If both boxes end seed 44, compare their frames and forward files.
5. Seeds 42 and 43: only after seed 44's rate is known; on exabox `exabox/stage1420.sh 42` first (copy
   `ref-s44/text-state.pt` to `ref-s42/` there), then `start1420.sh 42` on the same node; if hours do not allow, say so.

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
- seeds 42, 43: made 00:31 PST 12-07 (same script, one thread; `scratch-tmp/noise4243.sh` in the data folder), the chain
  finds them on disk. Rows sha256 (video / audio / condition):
  seed 42 983304346682b242d05f32eb45aea64fd0d0208f5c305ac8470df7d7cad0ffe3 /
  bb0049736757635b6fd6f67f958c2cceda992f136480159570327cddb92784c0 /
  ccf474aaa6d04b64996e8a89658a6c4901ce7feee12ac7678db381bae2f495de;
  seed 43 8507da4331f361f4ddb2b9cc127340d3e4dc4e949970d62f7d6b8d87e1acb3d0 /
  95aa470226dcbd33a9db3ad1a841c1dadddd2b6ef62aa5ccf6ef4126dc9f4e4e /
  e58f3456149161ee94dbcc1c1d4b56f55b62f8964207c050002e2cac396b490e;
  seed 44 291b63a011ae4d3c7d0a0f122c24e72858d8d79d8947bea5e06ff7e419123f49 /
  52374fc7a3026b0ccdf24dca1e5064cdeaf40316ad010baef510e1a0d472b49f /
  d38d8f9668b903f90a9870422d0ab9893f2ab712ec6616c88c95de2346849c3c.
- Against the device twins (task 1419, S job 450 and O job 449, tree 3170ed33b257): video and audio shas equal on all
  three seeds (the json keeps the first 16 hex). The condition (keyframe) noise is not in the twins' json: not compared
  directly; it is drawn first from the same generator and the video draw after it matches, so it is very likely equal.
- Run 5119's scratch files in /tmp (`/tmp/t1420-*`, 12 files) were moved to `/home/smarton/fasth3/data/t1420/scratch-tmp/`
  at 00:30 PST 12-07; nothing of this task is left in /tmp.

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
