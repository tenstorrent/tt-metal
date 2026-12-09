# Task 1542: CPU reference of the authors' code with references + an anchored first frame (ex4, seed 44)

Question: is the darkening of base-H3 reference clips after frame 0 (and the 3-5 levels at frame 0) in the authors' code
too, or only in our tree? Pass line: "the authors' code falls the same" = within 2 levels at frames 0, 8 and 24.

Our device rows (task 1524, arm lxr-fl, tree bb3645e89ac9, 243 frames, 1344x768, seed 44; full-range levels under the
first picture): frame 0 -3.6, frame 8 -14.5, frame 24 -40.1, frame 120 -41.3, frame 242 -3.7.

## State (2026-12-08 17:30 EST, run 5847)

Done (read only, nothing launched, no box touched):
1. The authors' Diffusers pipeline has NO "references + anchored first frame" mode.
   `/home/smarton/fasth3/data/t1124/venv-ref/lib/python3.10/site-packages/diffusers/modular_pipelines/minimax_h3/modular_blocks_minimax_h3.py:103-110`:
   with `references` given the workflow is ref2va and `image`/`last_image` are ignored. The anchored reference
   (`MiniMaxH3Reference(image=..., anchor="first"|"last")`) is our tree's own recipe
   (`models/tt_dit/pipelines/minimax_h3/packing_ref2va.py`, `references.py:140-190`): the picture's condition rows take the
   target's grid at the clip's own first/last frame time and no slot on the shared rotary clock.
2. So step 1 is a hybrid: the authors' ref2va code (transformer_ref + LightX2V ref2v v1.0, their scheduler, text encoder,
   VAE; fp32 CPU; 243 frames; video shift 12, audio shift 3; 4 forwards) with both prepared pictures
   (`/home/smarton/fasth3/data/t1524/lxr-fl/anchor-first.png`, `anchor-last.png`, 1344x768) as image references, plus a
   patch of the position ids after the authors' layout step (`before_denoise.py:622-703`) that reproduces our anchored
   layout: anchored rows get the target frame grid, time `float(num_text_tokens)` (first) or origin + span - rescale
   (last), and the target audio/video rows are rebuilt from origin `float(num_text_tokens)` (the authors' code moved the
   clock by 1.0 per picture). Plain prompt (text after "Generated video:" of ex4/prompt.txt). Start noise of the device arm
   via `--noise-dir` (as `tt-project/t1438/ref1438.py:380-415`) if the shapes fit, else the authors' own seed 44.
   It answers: does our device run leave a float32 CPU run of the same recipe with the authors' model code.
3. Evidence already on record (task 1296): the authors' code with both ex4 pictures as PLAIN references (158 frames,
   seed 44, `/home/smarton/fasth3/data/t1296/ref/ex4-158-s44/frames/`) falls after frame 0 as well: mean luma 117.9 at
   frame 0 (pictures 125.05), 77.2 at frame 24, flat about 75 after. Rows by this task's measure: ROWS-1296.txt (to do).
4. Route: the Beanfield route was down at 17:20 EST (ssh to yyz2-d26u02, yyz2-d30u08, yyz2-c31u02: "route (bridge or
   tunnel) down"). Quad's rows: d26u02 free (task 1536's chain is ahead for it), d35u08 timing cells, d30u08 and c31u02
   busy; exabox no usable node; blx06 held. The render cannot start in this run.
5. Coordinator update 17:28 EST: on the CPU clip also report the framing (push-in to a close two-shot in frames 64-144?),
   a sheet of frames 0, 47, 120, 200, 242 beside our lxr-fl clip, PSNR of frames 47 and 120 against the nearer of the
   first/last pictures (ours 10.7 dB at frame 47), and name the clip's path in the hand-off (a new task uses it as its
   authors'-code arm for video shift 6).

Next step (exact):
a. `tt-project/t1542/off1296.py` through `tt-project/harness/bin/fasth3-cpu`: `off` rows at frames 0, 1, 2, 4, 8, 24, 120 of
   task 1296's 158-frame clip beside our lxr-fl rows -> ROWS-1296.txt.
b. `ref1542.py` (copy of `tt-project/t1296/ref1296.py` + noise dir + the layout patch), the noise export, the layout check
   against our tree's `packing_ref2va`, the box scripts (from `tt-project/t1536/bean/`), the read script (off rows, sheet,
   PSNR).
c. Hand off `waiting` on route up + a free host from the machine list; render under `/mnt/raid/smarton/fasth3-t1542`
   (ledger entry first, nice 19, at most 16 threads, off CPUs 0-3 and 32-35), about 15 h for 4 forwards.

## State (2026-12-08 17:36 EST, run 5847, after the cheap first answer)

Done and committed: `read1542.py` (the measure, the PSNR, the sheet), `ROWS-1296.txt`.

Rows (full-range levels under the first picture, frame less a 16 px border):

| clip | f0 | f8 | f24 | f120 | last |
| --- | --- | --- | --- | --- | --- |
| authors' code, both ex4 pictures as plain references, 158 frames, seed 44 (task 1296) | -8.2 | -26.6 | -55.5 | -58.9 | -59.1 |
| ours lxr-fl, device, 243 frames (task 1524) | -3.6 | -14.5 | -40.2 | -41.3 | -3.7 |

So the authors' code with references also falls after frame 0, deeper than our anchored arm. It is not
the like-for-like arm (plain references, 158 frames, its own noise): the hybrid render below is.
Sheet `/home/smarton/fasth3/data/t1542/sheet-authors-plain-refs-158-ours-lxr-fl.png`: both repaint the
scene darker and push in on the two characters; ours is a close two-shot at frames 47 and 120 and is
back at the pictures' framing at 200 and 242. RGB PSNR of ours: frame 47 10.71 dB (last picture),
frame 120 10.90 dB (first picture); read1542.py reproduces the coordinator's 10.7 dB.

Start noise: no noise file is needed. In the authors' environment
- video `(1, C, 72, 48, 84)` then audio `(405*2, audio_latent_channels)` from one `torch.Generator().manual_seed(44)`,
- condition-first `(1, C, 1, 48, 84)` from `manual_seed(44 + 1000003)`, condition-last from `manual_seed(44 + 2000003)`,
each patchified; check `sha256(float32 bytes)[:16]` against `/home/smarton/fasth3/data/t1524/lxr-fl/arm.json`:
video 756ec1996d7212f7, audio f5a87675ae07fbcc, condition (cat of the two) 87c0e8f4c39335bb.

Layout patch (wrap `before_denoise.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence`):
after the original returns, with origin = number of text tokens: the two picture blocks take the target
frame grid, time origin (first) and origin + span - 5/3 (last; span = numpy sum of the per-latent spans);
audio rows and target rows are refilled from origin (no clock advance for the pictures). Check by tensor
against our tree's `packing_ref2va.build_ref2va_packed_sequence` at bb3645e89ac9.

Next step: write `ref1542.py` (copy of `tt-project/t1296/ref1296.py` + the seeded noise + the layout
patch + 243 frames), test noise shas and layout on blx04 through `fasth3-cpu`, write the box chain from
`tt-project/t1536/bean/`, wait model-free on the Beanfield route and a free host.

## State (2026-12-08 17:50 EST, after the 5th compaction)

Written, compile under the authors' venv python, not yet run:
- `ref1542.py`: copy of `tt-project/t1296/ref1296.py` + 243 frames + `--our-noise 1` (the four draws replaced by our
  arm's noise by seed, sha check against `--arm-json`) + `--anchored 1` (the authors' `build_ref2va_packed_sequence`
  wrapped: position ids rewritten to our anchored layout, `layout.pt` saved, `--layout-check <layout-tree-N.pt>`
  compares with our tree's by tensor). Stages `--stage text|probe|run` as in task 1296; forwards saved and replayed.
- `anchor1542.py`: the layout rewrite (`anchor_position_ids`), `check_against_tree`, `OurNoise`, `noise_rows_sha`.
- `tree1542.py <out> <N,N,...>`: in our tree's environment (bb3645e89ac9), no model: our packed sequence for two
  pictures anchored first and last at N text rows -> `layout-tree-<N>.pt`, and the noise shas by the tree's own draws.

Still to do, in order: (1) run `tree1542.py` and a check script in the authors' venv on blx04 through `fasth3-cpu`
(noise shas 756ec1996d7212f7 / f5a87675ae07fbcc / 87c0e8f4c39335bb; position ids equal by tensor); (2) the box chain
from `tt-project/t1536/bean/`; (3) wait model-free on the Beanfield route and a free host; (4) after the render:
`read1542.py` rows, sheet, PSNR, framing, the verdict and the note to sulphur.

## State (2026-12-08 17:45 EST, after the 6th compaction)

Done: the model-free proof of the hybrid's inputs passes (`check1542.sh`, commit c5b3aace2f5f; record
`/home/smarton/fasth3/data/t1542/layout/check.json`):
- position ids after the rewrite equal our tree's by tensor at N=272 (75674 rows, audio from 2288, video from 3098,
  origin 272.0, last picture at 675.3333, sha dcb5739ccd0ea7a1; 74394 rows differ from the authors' layout) and at
  N=2288 (77690 rows, last picture at 2691.3333, sha 38d19be774ddf5cd);
- the seeded noise equals the device arm's: video 756ec1996d7212f7, audio f5a87675ae07fbcc, condition 87c0e8f4c39335bb.
- The last picture sits at `origin + span - 5/3` (the clip's last pixel frame, inside the last latent frame), not at
  that latent frame's start: the assert in `anchor1542.py` was wrong and is fixed; the formula always matched.
- The rewrite depends on N only through the origin, so the box run goes without `--layout-check`; after the render
  read N from the fetched `layout.pt`, run `tree1542.py <out> <N>` and compare (`check_against_tree`).

Cost of the render (from task 1296's logs): text stage 755 s and 187 GB peak; fp32 run 128 GB resident after load at
158 frames; the 243-frame run about 200-250 GB and about 230 min a forward at 16 threads, so about 15 h for 4 forwards.
So: text stage and run both on the Beanfield host (needs `text_encoder` 63 GB, `transformer_ref` 62 GB, `vae` 9.8 GB,
tokenizer, processor, scheduler, audio parts, and the LightX2V ref2v file 1.3 GB), free memory at least 260 GB there.

Next step: the box chain in `tt-project/t1542/bean/` from `tt-project/t1536/bean/` (stage, job with text + run,
guard/look/status, go), launched with `ttp detach bean1542 --resumable --idle-ok "waits on the Beanfield route and the
render" -- bash tt-project/t1542/bean/go1542.sh`; then the hand-off `waiting` on its markers. After the render:
`read1542.py` rows, sheet (0, 47, 120, 200, 242), PSNR 47 and 120, framing 64-144, the verdict, the note to sulphur
(`ttp note --reply ab375718822603d0`), the clip's path in the hand-off, the box folder removed and the ledger closed.

## State (2026-12-08 17:50 EST, after the 7th compaction)

- `ref1542.py` has `--stop-file <path>`: when the file exists the run leaves with exit 75 after the next saved state
  (a block checkpoint every 5 blocks, or a forward); a relaunch goes on from it. The box's guard writes that file.
- Cost rows of task 1296's 158-frame fp32 run on blx04 (the base of the estimate): 8 threads, head-chunk 2, cap 220 GB,
  rss after load 132.2 GB, peak 155.1 GB, 826.5 min for 4 forwards; text stage 755 s, 187 GB peak. For 243 frames:
  peak about 183 GB, about 250 min a forward at 16 threads, about 17 h in all. The host needs 240 GB available, 200 GB disk.
- Parts of MiniMax-H3 the render loads: audio_scheduler audio_vae processor scheduler tokenizer vae text_encoder
  transformer_ref + model_index.json (+ modular_model_index.json copied from the stage). `transformer` is not needed.
  Hash list: blx04's /home/smarton/models/minimax-h3/SHA256SUMS (lines `<sha>  ./<part>/<file>`).
  Adapter: lightx2v/Minimax-h3-Turbo, minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
  (sha256 e470d3043fb3b8b4f8f77be39e3498071d18f09fd8658150eeb5bc6bb9a32d43), fetched tokenless on the box.
- Box chain: `tt-project/t1542/bean/` (stage, job, guard, look, status, go), made from `tt-project/t1536/bean/`.
  Hosts tried in order: yyz2-c28u02 yyz2-c28u08 yyz2-b20u20 yyz2-d30u08 yyz2-c31u02 yyz2-d26u02 (not d35u08: timing cells).
  Box folder /mnt/raid/smarton/fasth3-t1542, out folder ref-lxr-fl-s44, fetched to /home/smarton/fasth3/data/t1542/ref-lxr-fl-s44.
  Markers: /home/smarton/fasth3/data/t1542/started/{host,told,ledger,staged,launched,fetched,FAILED,DEADLINE}.
- Next step: write and launch the chain (`ttp detach bean1542 --resumable --idle-ok "waits on the Beanfield route and the
  render" -- bash tt-project/t1542/bean/go1542.sh`), then hand off `waiting` on the markers. After `fetched`: the read
  (read1542.py), the layout check at the real N, the conclusion, the reply to sulphur, the box clean-up.

## State (2026-12-08 18:20 EST, after the 8th compaction): the chain is written, staged and launched

- `ref1542.py`: the clip export tolerates a box without ffmpeg (the frames in `<out>/frames/NNNN.png` are the record; make
  `cpu.mp4` on blx04 from the fetched frames if it is missing). Commit 0e1f8e72e131.
- The workflow `ref2va` expects only `audio_scheduler audio_vae processor scheduler text_encoder tokenizer transformer_ref vae`
  (+ the two config-made processors): `transformer` is not fetched to the box (checked in the reference venv, no weights loaded).
- Chain in `tt-project/t1542/bean/`: `stage1542.sh` (local stage `/home/smarton/fasth3/data/t1542/stage/fasth3-t1542`, 13 files,
  60 hash lines of the parts, 1 of the adapter), `go1542.sh` (the driver on blx04: picks a free Beanfield host of the list, tells
  the owners, ledger entry, rsync of the stage, launch, watch, fetch), `job1542.sh` (on the box: venv, weights from the lane or a
  tokenless fetch, the text stage, the run stage), `guard1542.sh` (writes the stop file when a device user appears),
  `look1542.sh`, `status1542.sh`. Box folder `/mnt/raid/smarton/fasth3-t1542`; CPUs 16-31, 16 threads, nice 19; needs 240 GB of
  available memory and 200 GB of disk.
- Launched as `ttp detach bean1542 --resumable --idle-ok ...` (log `go1542.log` in `/home/smarton/fasth3/data/t1542/`, markers in
  `/home/smarton/fasth3/data/t1542/started/`: `host`, `told`, `ledger`, `staged`, `launched`, then `fetched` | `FAILED` | `DEADLINE`).
- After `fetched`: the clip is `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/` (`frames/0000.png`..`0242.png`, `cpu.mp4` if the
  box had ffmpeg). Then: `read1542.py authors-hybrid=<that>/frames ours-lxr-fl=/home/smarton/fasth3/data/t1524/lxr-fl/frames.yuv
  --out /home/smarton/fasth3/data/t1542 --sheet 0,47,120,200,242` (off rows at 0, 1, 2, 4, 8, 24, 120; PSNR at 47 and 120; the
  framing of frames 64-144), the layout check at the real N from the fetched `layout.pt`, the conclusion, the reply to sulphur
  (`ttp note --reply ab375718822603d0`), the box folder removed and the ledger entry closed, `ttp obligation receipt o569`.

## State (2026-12-08 18:30 EST, run 5867): off yyz2-d26u02 is ordered; no chain runs; the wait is a probe of the two hosts left

Orders: update of 18:13 EST (user message id 4245): the owner of ten Beanfield boxes asked for all workloads to
stop; nothing of ours starts again on yyz2-b20u08, yyz2-c28u02, yyz2-c31u08, yyz2-d27u08, yyz2-c21u02,
yyz2-d30u20, yyz2-b20u20, yyz2-d35u08, yyz2-d26u02, yyz2-c28u08. Hosts left: yyz2-d30u08 and yyz2-c31u02.
Update of 18:26 EST (the coordinator's answer to my escalation): NO further ssh try to yyz2-d26u02; task 1548
has my job's pids and ends them once ssh passes; keep the chain on blx04 stopped and wait model-free for one of
the two hosts (Quad's row free, one render per host, never beside another task's render) to stage the render.

Done in run 5867:
- Local chain stopped 18:19 EST (`ttp detach --stop bean1542`; no go1542 process on blx04).
- The box holds no result (ref-lxr-fl-s44 there had only node, pid, run.log; the job was in its text stage):
  nothing was copied, the whole folder /mnt/raid/smarton/fasth3-t1542 (137 GB) may be removed.
- `bean/go1542.sh`: CAND is the two hosts left; a GONE list refuses the ten boxes in `free()` and at the host
  marker; `go1542.sh --probe` is one read-only look (exit 0 when a host reads free now; it starts nothing).
  Old markers are in /home/smarton/fasth3/data/t1542/started.d26u02-stopped, old state files in old.d26u02/.
- I had relaunched the chain at 18:23 EST (limited to the two hosts); after the 18:26 EST update I stopped it
  again at 18:27 EST. It had only looked (both hosts busy): nothing staged, no note to owners, no ledger entry.
- Notes: Quad and tt-buddy got the correction of the 18:09 EST note; sulphur got a request (3cd3b929e661af75)
  to leave room for the clean-up ssh.

OPEN, with task 1548 now: the job on yyz2-d26u02 was NOT ended by me. At 18:19:04 EST its processes still ran
as user smarton: 625502 (pgid 625502, the `bash -c env CPUS=16-31 ... job1542.sh` shell), 625503 (job1542.sh),
660894 (pgid 660894, guard1542.sh 625503), 660896 (nice 19, `ref1542.py --stage text`). Sulphur recorded a
known outage on the box at 18:19 EST ("withdrawn for a MachGen customer"); the hook refused my ssh at
18:19:16, 18:19:39, 18:22:54 and 18:26:47 EST. The guard has no per-task entry; only sulphur or the user
changes the record (sulphur was asked at 18:25 EST by the coordinator). The note `t1542: off yyz2-d26u02`
is NOT written by me: I never saw the processes gone. Machine change 8278 (the folder) is open; task 1548
removes the folder and closes it. The job does not end by itself (only on a stop file $T/stop).

Wait: `retry_when` is `bash tt-project/t1542/wake1542.sh` (= `go1542.sh --probe`: yyz2-d30u08 or yyz2-c31u02
reads free now). At 18:28 EST: yyz2-d30u08 busy (Quad's row: a run.sh process), yyz2-c31u02 busy (Quad's row
#15372 run.sh; tray 4 PCIe fault DIIM-916).

Next step when the probe passes (one command, then a wait):
  ttp detach bean1542 --resumable --idle-ok "waits on the Beanfield route and the render" -- bash tt-project/t1542/bean/go1542.sh
It reads the host free twice, tells Quad, tt-buddy and sulphur, records the machine change, stages, launches
and watches. Hand off `waiting` on the `ttp detach --check <rc>` line it prints (standard tier for the read).
After `started/fetched`: the read as in the 18:20 EST section above (rows, sheet, PSNR, framing, layout check at
the real N, conclusion, reply to sulphur ab375718822603d0, box folder removed, ledger closed, o569 receipt).

## State (2026-12-08 21:05 EST, run 5927): chain running again, waits for a free host

Wake: the probe read yyz2-d30u08 free at 20:46 EST; by the chain's first look (20:52 EST) Quad's row was busy
again (#15425 smoke, then more of Quad's short jobs). Free gaps on that host are short, so the chain itself
has to catch one: it runs now and looks every 95 s.

Changed in this run (go1542.sh, look1542.sh; no change to the render rig):
- A host is taken only after two free looks in a row that are at least 3 minutes apart and come from two
  different writes of Quad's row (`updated=`), as the coordinator ordered task 1495 on 12-08 05:50 PST.
- yyz2-c31u02 is never taken by the chain itself: FastH3's queue there is task 1536, task 1495, then this task
  (coordinator, 16:15 PST 12-08), and the coordinator wakes the next one with an `urgent:` line. That wake
  writes the turn file `/home/smarton/fasth3/data/t1542/turn-yyz2-c31u02` (touch it), then the chain's own
  free rule still has to pass there. Quad's soak row on that host reads busy, so a CPU-only start beside the
  soak also needs the coordinator's word on how the row is to be read; the chain does not guess it.
- look1542.sh counts as another render any process under another task's /mnt/raid/smarton/fasth3-tNNNN or
  fasth3-refNNNN folder (set-up, guard, staging), not only a running ref1NNN.py. Three other chains watch
  yyz2-d30u08 (task 1495's two arms, task 1536); theirs see ours by the same kind of rule.

Chain: `ttp detach bean1542b --resumable --idle-ok ... -- bash tt-project/t1542/bean/go1542.sh`, started
21:00 EST (detach pid 1340891). The first chain of this run (bean1542, 20:52 EST) was stopped with
`ttp detach --stop bean1542` for the rule change; it had taken no host, staged nothing, told nobody.
Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5927/bean1542b.rc` (full paths
in result.json). Markers as before in /home/smarton/fasth3/data/t1542/started/ (`fetched`, `FAILED`,
`DEADLINE` end it). Host deadline 18 h from 21:00 EST, render deadline 48 h.

Nothing of this task ran on any of the ten withdrawn boxes in this run, and no ssh went to yyz2-d26u02.

Next step at the wake (the chain has ended):
- `started/fetched`: the read as in the 18:20 EST section (rows at 0, 1, 2, 4, 8, 24, 120; sheet 0, 47, 120,
  200, 242; PSNR at 47 and 120; framing of frames 64-144; layout check at the real N; conclusion; reply to
  sulphur ab375718822603d0; box folder removed and ledger entry closed; o569 receipt). Clip path for the
  hand-off: /home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/.
- `started/FAILED` or `DEADLINE`: read the marker, go1542.log and the job's last 20 log lines first.
- The chain died with no marker (a reboot it did not survive): start it again with a new detach name; it
  resumes from the markers.

## State (2026-12-09 00:54 EST, run 6030): the render moved to yyz2-c21u08

Coordinator updates of 00:45 and 00:51 EST 12-09: a CPU host is free now, do not wait for yyz2-c31u02;
Quad's soak on yyz2-c21u08 stopped at 00:38 EST and the box is FastH3's; start at once, no wait on
Quad's box-status row; files under 150 G (lane task 1593 plans about 390 G of the 880 G disk).

- Stopped the waiting chain `bean1542b` with `ttp detach --stop bean1542b` (it had taken no host).
- Read-only looks at yyz2-c21u08: in `machines.allowed`; occupancy free; soak unit `tray-reliability`
  inactive; no process holds a chip; 64 CPUs (one socket), load 4-9; 506 GB of memory available;
  `/mnt/raid` 730 GB free; lane task 1593's `models/` folder still empty, so the job fetches the weights
  itself (public Hugging Face, no token, sha256 against blx04's lists).
- Scripts changed (commit 174eed615b9f): `go1542.sh` (T=/mnt/raid/smarton/fasth3-c21u08/cpu1542,
  CAND=yyz2-c21u08, CPUS=40-63, THREADS=24, DISK_GB=260; on this host a look with `soak=0 chip=0` counts as
  free when Quad's row is not `ok:`; refuses when the load is over half the CPUs; the start note goes to
  Quad only), `job1542.sh` (accepts the new folder; lane folder /mnt/raid/smarton/fasth3-c21u08 read-only;
  no fetch under 250 GB free), `look1542.sh` (fields soak, chip, load; own processes also `*cpu1542*`).
- Chain: `ttp detach bean1542c --resumable --idle-ok ... -- env LOOK_GAP_S=60 bash tt-project/t1542/bean/go1542.sh`
  (detach pid 1791724). Log `/home/smarton/fasth3/data/t1542/go1542.log`, markers in
  `/home/smarton/fasth3/data/t1542/started/`.
  Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/6030/bean1542c.rc`.
- The clip arrives in `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/` (243 frames and `DONE`), marker
  `started/fetched`. A new FastH3 task uses that path as its authors'-code arm.

Next step at the wake (chain ended, `started/fetched` exists): steps 2 and 3 of the spec and the framing
update, as listed under "At the wake" above; then remove the box folder cpu1542 with the undo line of the
ledger entry whose id is in `started/ledger` and close that entry, send the reply to sulphur and the o569
receipt.
If the chain ended with `started/FAILED` or `DEADLINE`: read the last lines of `go1542.log` and of
`bean-ref.log` on the box (`status1542.sh` there) before naming a cause.
The ten withdrawn boxes of message id 4245 stay untouched (list `GONE` in `go1542.sh`).

Later in run 6030 (01:00 EST 12-09):
- The chain took yyz2-c21u08 after two looks (00:53 and 00:55 EST), told Quad (note fa9be923d1540b68),
  recorded ledger entry 8476, staged and launched the job at 00:56 EST. The job built its environment and
  fetches the weights on the box (33 GB after 4 minutes).
- `go1542.sh` now also sends order o569 a progress line every 100 minutes between forwards (commit
  97284fb1baf4; file `go1542.beat`). For that the chain was restarted: `bean1542c` stopped with
  `ttp detach --stop`, the running chain is **`bean1542d`** (detach pid 2031963); the job on the box was
  not touched by the restart.
  Wait check now: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/6030/bean1542d.rc`.
- To check at the wake: the size of the box folder (the coordinator's limit is 150 G; weights about 140 G
  plus the environment).

## State (2026-12-09 10:00 EST, run 6300): read after Quad's chip resets; the render is in its decode

Coordinator update of 09:53 EST 12-09: Quad reset chips on yyz2-c21u08 at 09:24-09:26 and 09:45 EST (host not
rebooted); one read-only look ordered. Looks at 09:56 EST (ssh, read-only: `bin/status1542.sh`, `ps`, `/proc`):
- Process alive: pid 2445088 (`ref1542.py --stage run`), nice 19, 71 threads, 24 busy (11982 CPU ticks in 5 s),
  RSS 152 GB, peak 174 GB. Host up 10 h 11 min (no reboot since the 00:56 EST start), 1-minute load 27.0.
- All 4 forwards kept: forward 1 03:16, 2 05:22, 3 07:31, 4 09:34 EST (about 125 min each; `forward03.pt` written
  14:34:01 UTC, x std 0.8306 after forward 4). Since 09:34 EST the pipeline is in the CPU VAE decode; no frame
  and no DONE yet.
- Folder 139 G (limit 150 G), /mnt/raid 164 G free (lane task 1593's files took the rest; 100 G must stay free).
- Chain `bean1542d` (run dir 6030) still runs and needs no change: it looks every 4 minutes, ends with
  `started/FAILED` when the process is gone without an exit code on 4 looks, and fetches the clip otherwise.
  If the decode dies, the forwards are on disk: `ref1542.py` has a replay stage for "a run killed in its decode"
  (option `--replay-only`) instead of a new 8 h render.

Wait check (unchanged): `tt-project/harness/bin/ttp detach --check tt-project/state/runs/6030/bean1542d.rc`.
Next step at the wake: as in the 00:54 EST section (`started/fetched`: steps 2 and 3, the framing update with
`read1542.py`, the reply to sulphur ab375718822603d0, box folder removed with the undo of ledger entry 8476 and
the entry closed, o569 receipt; `FAILED`/`DEADLINE`: read the marker and the logs first).

## State (2026-12-09 11:15 EST, run 6318): the clip is read; result and conclusion

The render ended on yyz2-c21u08 and is fetched whole: `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/` (`frames/0000.png`
to `0242.png`, `authors-export.mp4` with sound, `forward00.pt` to `forward03.pt` with x, xa, timestep, v, va of each
forward, `final-latent-video.pt`, `layout.pt`, `record.json`, `run.log`). No `cpu.mp4`: the box has no ffmpeg.

Read with `read1542.py` (off = mean of Y - (0.859 P + 16) less a 16 px border, over 0.859; full-range levels under the
first picture) and `cmp1542.py` (new; output in `/home/smarton/fasth3/data/t1542/CMP-ours-authors.txt`):

| clip | f0 | f1 | f2 | f4 | f8 | f24 | f120 | f242 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| authors' code, our anchored layout, CPU fp32, same noise | -2.93 | -4.11 | -4.69 | -5.75 | -11.19 | -36.26 | -44.78 | -3.12 |
| ours lxr-fl (device, task #1524, job 194) | -3.63 | -4.58 | -5.68 | -7.90 | -14.53 | -40.15 | -41.26 | -3.73 |
| ours minus authors' | -0.70 | -0.47 | -0.99 | -2.15 | -3.34 | -3.89 | +3.52 | -0.61 |

- By the rule written before the clip was opened (within 2 levels at frames 0, 8 and 24): frame 0 passes (0.70), frames 8
  and 24 miss it (3.34 and 3.89). By the letter: "ours falls more" at frames 8 and 24.
- In substance: the fall is in the authors' code too, same recipe and noise: -36.3 of our -40.2 at frame 24, and in the
  middle the authors' clip is 3.5 levels darker than ours. The 3 levels at frame 0 are the authors' too (-2.9 against
  -3.6). So the darkening after frame 0 with references is the recipe's own (LightX2V ref2v v1.0, 4 forwards, first + last
  pictures as anchored references), not a loss in `_call_ref2va`. HyperFlow on the same route does not have it on the
  device (task #1524: hfr-fl -3.1, -4.3, -5.0, -5.7, flat at -5.8).
- Mean luma every 8th frame: the authors' falls until about frame 40 (126 117 104 92 86 85 84 ...), ours falls faster and
  stops higher (125 114 100 88 87 89 88 ...).
- Framing (sheet `/home/smarton/fasth3/data/t1542/sheet-authors-hybrid-ours-lxr-fl.png`, frames 0, 47, 120, 200, 242):
  the authors' clip keeps the pictures' wide framing all through (darker and greyer in the middle, the characters move,
  no push-in). Ours pushes in to a close two-shot at frames 47 and 120 and is back at 200. PSNR against the nearer picture
  (RGB): authors' 13.81 dB at frame 47 and 13.84 dB at frame 120; ours 10.71 dB and 10.90 dB. The push-in is ours only.
- Inputs equal: position ids of the box's layout equal our tree's by tensor (max difference 0; the token tags differ
  only in 268 text rows, where `tree1542.py` passed zeros for the text tags and the box had the encoder's real tags), noise
  shas equal the device arm's, our clean picture rows against the reference's forward-1 input PCC 0.99994 and 0.99995.
- Latents: final latent PCC per latent frame 0.9998 at frame 0, 0.94 at 4, 0.74 at 8, about 0.5 to 0.6 in frames 12 to
  42, 0.95 at 54, 0.9985 at 71. Frame against frame (RGB PSNR): 40.1 dB at frame 0, 23.1 at 8, 15.8 at 24, 12.7 to 13.4
  in frames 47 to 144, 22.0 at 200, 40.7 at 242.
- Which forward: the device arm of task #1524 kept only its final rows, so the first forward at which ours leaves the
  reference cannot be read from records, and this task runs no device job. What the reference's own states say: its
  clean-latent prediction after forward 1 (x + sigma v) already has PCC 0.929 with its final latent in latent frames 12
  to 42 (0.984 after forward 2, 0.997 after 3); ours has 0.49 with that forward-1 prediction and 0.55 with the final. So
  the middle of the clip is decided in forward 1, and ours most likely leaves there (not proven).

Left for follow-ups (in the hand-off): (a) one device job of arm lxr-fl that dumps the encoder output and x and v of
each forward, compared per forward and latent frame with `forward00.pt` to `forward03.pt`; then the code change where it
points. (b) a CPU reference of HyperFlow on the references transformer, only if (a) leaves it open (about 17 h of CPU).

Done in this run besides: the reply to sulphur (`ttp note --reply ab375718822603d0`), the box folder removed and ledger
entry 8476 closed, obligation o569 progress and receipt.

### Closed out (2026-12-09 11:35 EST, run 6318)

- Reply to sulphur sent: note 9963176f308bb505 (reply to ab375718822603d0), text in `REPLY3-sulphur.txt`.
- yyz2-c21u08: every file of `ref-lxr-fl-s44` on the box is on blx04 with the same size (265 files; `text-state.pt`, the
  encoder output of the reference, and `noise-*.pt` fetched in this run); no process of ours ran there; the folder
  `/mnt/raid/smarton/fasth3-c21u08/cpu1542` (139 G) is removed and ledger entry 8476 is closed. A later CPU render there
  starts again from `bean/stage1542.sh`.
- Obligation o569: progress recorded. No receipt from this task: o569 is the whole order of message id 3552 with many
  tasks, and this task's part leaves two follow-ups open.
- The saved time of a forward is 1 - sigma (video first: 0.0, 0.027, 0.0769, 0.2; audio 0.0, 0.1, 0.25, 0.5; picture
  rows 0.999), and v points from the noise to the clean latent: clean prediction = x + sigma v (forward 4's reads PCC
  1.000 with the final latent, the check in `cmp1542.py`).
- No device job, no speed measurement and no code change in this task. No variant clip was read.
