# Task 1536: Flash seed 42, one whole bf16 CPU clip of the authors' code

Order o569. CPU only, no device job, no timing. `no_push`: clips, rows and notes only.

## State after run 5970 (2026-12-08 22:47 EST): DONE, answer (b). It replaces the sections below where they differ

Answer: the authors' bf16 format does NOT move the camera on seed 42. It holds still like float32.

| clip | sign text sway | leaves sway | frames in a row at 3.0 px or more | rule |
| --- | --- | --- | --- | --- |
| float32 CPU (task 1446, yyz2-c28u02) | 0.05 px (frame 87) | 0.07 px (frame 102) | 0 | holds still |
| bf16 CPU (this task, yyz2-c31u02) | 0.05 px (frame 104) | 0.06 px (frame 68) | 0 | holds still |
| device arm O (blx04 job 141, tree 10155687b2b4) | 6.64 px (frame 88) | 6.27 px (frame 88) | 37 from frame 70 | moves as a camera move |

- Seen by eye too (RULE: a number counts only after videos and crops agree): `windows-text-small.jpg` and
  `windows-leaves-small.jpg` (the rule's two windows at frames 24, 48, 72, 88, 106, with |f - f24| x4 under each row) are
  near black for float32 and bf16 and show bright doubled edges for O; the stack and diff videos say the same.
- The bf16 clip is a truly different run from float32, not a copy: velocity differs by 4.15 % at forward 1 rising to
  13.07 % at forward 6, final video latents 7.07 % apart (`rows/fwd.txt`). It still holds the camera.
- How bf16 was confirmed: `--transformer-dtype bfloat16` passed (bean/job1536.sh:85); run.log's "transformer dtype
  torch.float32" is only the first parameter, which sits in a module the authors' class keeps in fp32
  (`_keep_in_fp32_modules`, transformer.py:129-130); the process held 29.4 GB (float32 reference 57.8 GB).
  `dtype1536.py` (are kept outputs bf16-exact?) decides nothing: 0.0 % exact in both runs.
- First frames (do not change the answer): bf16 as sharp as float32 (sharp_mean 74.7 against 75.0, 0.996), flicker on
  still pixels 0.602 against 0.656, luma against the start picture -1.0 at frame 1 to -5.3 at frame 96 (float32 -0.4 to
  -5.1; device O -1.4 to -6.0). Defect to name: both CPU clips darken slowly by about 4.5 grey levels over the clip,
  the same in float32 and bf16; the device darkens a little more and earlier.
- Task 1553's checkers: step1553 says "motion too small to tell" for both (median step bf16 0.12 px, O 0.24 px a
  frame, no long or short step) = pan step not known. fold1553: the frame difference rises once every 24 frames in
  both (phase 18; bf16 frames 42, 66, 90; O frames 18, 42, 66, 90), and in the float32 clip as well.
- Not known: one sample of the authors' format (forward 1 made on blx04 with 8 threads by task 1517, forwards 2-6 on
  yyz2-c31u02 with 16 threads; bf16 rounding differs with both). Seeds 44 and 43 were not rendered in bf16. Whether a
  pan step exists (motion too small). Which block of the device's forward 0 carries the fixed error.
- Next step, named and NOT started: the per-block read of forward 0, device against CPU (task 1517 found about 9 %
  shared error at forward 0 on every device arm).
- Files: clip `/home/smarton/fasth3/data/t1536/ref-bf16-s42/` (bf16-s42.mp4 sha256 e4b570654cbca835... in read/);
  read outputs `/home/smarton/fasth3/data/t1536/read/` (FILES.txt lists them); pair video
  `/home/smarton/fasth3/data/t1536/read/pair-bf16-left-device-O-right.mp4`; rows copied to `rows/` here.
  No folder under /home/smarton/fasth3/private/flash/ was made: answer (a) alone asks for it.
- Clean-up done: `/mnt/raid/smarton/fasth3-t1536` removed from yyz2-c31u02 (39 GB; checked gone, no process of ours
  left; Quad's tray-test processes untouched), machine change #8342 closed. Render ended 22:38 EST 12-08.
- Scripts added this run: `fwd1536.py`, `windows1536.py`, `dtype1536.py`.


## State after run 5922 (2026-12-08 21:00 EST): READ THIS FIRST, it replaces the sections below where they differ

- blx04 restarted at 20:43 EST 12-08 and ended the chain of run 5891. The render on yyz2-c31u02 was not touched by it:
  pid 429571 (nice 19, cores 16-31), guard pid 464548, forward 3 saved 20:47 EST, forward 4 at block 28/50 at 20:53 EST.
- The chain is started again with the same command (it adopts the render through its markers in
  `/home/smarton/fasth3/data/t1536/started/`): `ttp detach go1536 --resumable --idle-ok "..." -- env CAND=yyz2-c31u02
  bash tt-project/t1536/bean/go1536.sh`, pid 83394, rc `tt-project/state/runs/5922/go1536.rc`.
  Probe: `bash tt-project/t1536/probe1536.sh /home/smarton/fasth3/tt-metal/tt-project/state/runs/5922/go1536.rc`.
- Likely times: forward 4 kept about 21:16, forward 5 about 21:45, forward 6 about 22:14, clip on blx04 about
  22:30-22:40 EST 12-08 (conservative 23:30 EST).
- Coordinator update of 20:53 EST: the device test on the box (pid 915578, pytest with a chip open since 20:17:01 EST)
  is the H3 stage of Quad task 15422's soak (tray-test `reliability.sh` since 19:19 EST, log `/mnt/raid/smarton/t15422/rel`;
  `ttp machines activity yyz2-c31u02` shows Quad's lock). Progress line `FIRST: host yyz2-c31u02: ...` posted about 20:55 EST.
  One note to Quad is queued (2840c55e8bc4ec6b): may our CPU work stay beside it. Until Quad answers the render goes on;
  if Quad says stop: end the render with its state saved and hand back. Two ways, both keep the saved forwards:
  a non-empty `/mnt/raid/smarton/fasth3-t1536/stop` (the rig leaves between two forwards with exit 75, up to 28 minutes
  later; an empty stop file is an owner's pause and the chain waits on it), or at once by the render's own pid
  (429571, then the guard 464548; the forward in work is lost, the kept ones stay). Stop the chain on blx04 first
  (its own pid, `ttp detach --check` names the job): on exit 75 it waits for a free box and starts the render again.

### The read, ready to run (written and tried in run 5922)

`bash tt-project/t1536/read1536.sh` (about 1 minute, all through fasth3-cpu). It checks RULE.txt's sha256 first, then
writes into `/home/smarton/fasth3/data/t1536/read/`: `bf16-s42.mp4` (the one encode), `bf16-s42.yuv`, `step1553.txt`,
`fold1553.txt` (task 1553's checker on the bf16 clip and on device arm O), `bgshift.txt`, `rule.txt` (RULE.txt's three
conditions by `rule1536.py`, per clip and window), `stack-*.mp4` (difference video under the colour video), `crops-*.png`,
`perframe.txt`, `first.txt`, `dark.txt`, `pub.txt` (float32 | bf16 | O) and `pair-bf16-left-device-O-right.mp4`
(1280 px wide, labelled). It judges nothing. Do not call `tt-project/t1446/post1446.sh`: it posts a box-free note.
Dry run with the float32 reference in the bf16 clip's place: `/home/smarton/fasth3/data/t1536/read-test/` (rule.txt
there repeats the known rows: float32 0.05 / 0.07 px, O 6.64 / 6.27 px with 37 frames in a row at 3.0 px or more).

### Order of the next wake (the update of 20:20 EST comes first)

1. `bash tt-project/t1536/read1536.sh`, then read `read/step1553.txt` and `read/fold1553.txt` and post
   `ttp note "FIRST: pan step: device twin <...>; authors' code on CPU (bf16, host yyz2-c31u02, seed 42, 107 frames,
   1344x768) <has it at frames ... | clean | motion too small to tell>; render ended <time>"`.
   The device twin's half is known from the dry run (same clip, same script): step1553.py: median step 0.24 px (phase
   correlation), no long or short step: motion too small to tell. fold1553.py: the frame difference rises once every 24
   frames for about 9 frames (frames 37-45, 61-69, 85-93; peaks at 41, 65, 89 with 2.9, 4.6 and 4.6 times the neighbours'
   median; top phase 18, median r 3.72, 4/4; next phase 14 at 2.99, so no single phase stands alone). The float32 CPU clip
   of the authors' code (task 1446) shows the same rhythm at the same frames, stronger (frames 9-14, 37-46, 61-69, 84-94;
   peaks 2.7 at 41, 9.2 at 65, 9.4 at 89). That is a burst once a second, not one long step; whether it is the model or
   the scene (same prompt and start noise in both) the clips do not say.
2. Then `read/rule.txt`, the stack videos and crops (look at them), the first-frames rows, and the answer (a) or (b) as
   RULE.txt says: `ttp note "FIRST: ..."`. Say that forwards 1-5 ran on another host and thread count than forward 0.
3. (a): copy the pair and the stack videos to a new folder under `/home/smarton/fasth3/private/flash/` and name it.
4. Clean-up: `ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1536` (only that folder; check it is gone and no process
   of ours is left: the tray-test processes under the same account are Quad's, never touch them), `ttp machines change
   close 8342`, `ttp obligation receipt o569 "<evidence>"`, rows copied to `tt-project/t1536/rows/` and committed.

## State after run 5891 (2026-12-08 19:35 EST): READ THIS FIRST, it replaces the sections below where they differ

Coordinator update of 19:15 EST 12-08: yyz2-c31u02 counts as usable for CPU-only work while Quad's row reads no
(tray 4 repair, DIIM-916; Quad's soak #15422 runs on its chips). Done in this run:

- Read of the box at 19:25 EST (read-only): ssh answers, `ttp occupancy yyz2-c31u02 --step test` free, 64 CPUs
  (EPYC 9354P, 32 cores x 2), load 2.7, 514 GB memory available, 774 G free on /mnt/raid, weka's two pinned
  threads on CPUs 1 and 2 (siblings 33, 34), only small system processes, no FastH3 process or folder. Usable.
- Cores taken: 16-31, 16 threads, nice 19 (the earlier sizing; half of the 30 non-weka cores). Their siblings
  48-63 run nothing of ours. CPUs 0, 3-15, 32, 35-47 stay for check overflow and task 1551's scoring.
- `bean/go1536.sh`: `NOROW` (default yyz2-c31u02) names hosts where Quad's row is not read; memory (100 GB),
  disk (60 G), no other FastH3 render or claim, and `ttp occupancy` still decide. On such a host the job gets
  `CHIP_STOP=0`: `guard1536.sh` only logs a chip held by others (Quad's soak holds them all day) and writes no
  stop file. An owner's empty stop file (`touch /mnt/raid/smarton/fasth3-t1536/stop`) still pauses the render.
  At launch the chain writes the note `FIRST: render on <host> since <time>, cores <list>, ETA <time>`.
  `job1536.sh` writes `/mnt/raid/smarton/fasth3-t1536/CLAIM.txt` (task, CPUs, pid). The chain writes the CPUs to
  `/home/smarton/fasth3/data/t1536/started/cores` beside the host marker other tasks' chains read.
- Files kept from yyz2-d26u02 (`/home/smarton/fasth3/data/t1548-kept/yyz2-d26u02/fasth3-t1536/`): only
  forward00.pt, which is task 1517's seeded forward. No later forward: the render starts over from it.
- The run log's line `transformer dtype torch.float32` does not mean float32 weights: it prints the first
  parameter only, and the authors' class keeps some modules in float32 on purpose (`_keep_in_fp32_modules`:
  the base list plus `endpoint_time_embedder` and `wscale`, src/hyperflow_h3_flash/transformer.py:129). Our call
  is the authors' own (`from_pretrained(..., torch_dtype=torch.bfloat16)`, pipeline.py), and task 1517's bf16
  forward 0 parts from the float32 one by 4.13 %, so the blocks do run in bf16.
- Ledger entry #8279 (yyz2-d26u02) no longer shows in `ttp machines change list yyz2-d26u02`: task 1548 closed it.
- Chain started at 19:23 EST: `ttp detach go1536 --resumable --idle-ok ... -- env CAND=yyz2-c31u02 bash
  tt-project/t1536/bean/go1536.sh`; rc file `tt-project/state/runs/5891/go1536.rc`; log
  `/home/smarton/fasth3/data/t1536/go1536.log`. It tells Quad, tt-buddy and sulphur, adds the ledger entry
  (undo `ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1536`, expires in 3 d), stages, launches, notes each
  kept forward and fetches the clip to `/home/smarton/fasth3/data/t1536/ref-bf16-s42`.

- 19:26 EST: staged and launched on yyz2-c31u02; ledger entry #8342; notes to Quad, tt-buddy and sulphur queued;
  the chain wrote `FIRST: render on yyz2-c31u02 since 19:26 EST 12-08, cores 16-31 ..., ETA 23:56 EST 12-08`.
  At 19:28 EST the set-up had built its venv, fetched the H3 parts and was fetching the Flash weights.
- Hand-off `waiting`, `retry_when` `bash tt-project/t1536/probe1536.sh
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/5891/go1536.rc`.

### If the box is taken for the repair

The chain ends with `started/FAILED` (job gone without an exit code, or no route). Then: fetch what forwards can
still be read (`rsync` of `ref-bf16-s42/forward0?.pt`) if ssh answers, move `started/` aside, note it, and go
back to the wait with `bash tt-project/t1536/wake1536.sh` as `retry_when`. A later start seeds from the last
kept forward (copy it into the stage's `seed/` beside forward00.pt and let `job1536.sh` copy both). No ask.

### Exact next step on the wake after the probe passes

1. `ls /home/smarton/fasth3/data/t1536/started/`: `fetched` -> the read; `FAILED` or `DEADLINE` -> read
   `go1536.log`'s last lines and the marker first.
2. The read by RULE.txt (`sha256sum -c tt-project/t1536/RULE.txt.sha256` first, before opening the clip):
   `tt-project/t1446/bgshift1446.py` on the bf16 clip beside `/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42`
   and `/home/smarton/fasth3/data/t1517/out/flasho1517`, the difference videos, first-frames sharpness and luma
   (through `tt-project/harness/bin/fasth3-cpu`).
3. `ttp note "FIRST: ..."` with the answer (a) or (b); for (a) the pairs under a new folder in
   `/home/smarton/fasth3/private/flash/`.
4. Clean-up: `ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1536` (only that folder), check it is gone and no
   process of ours is left, `ttp machines change close <id in started/ledger>`, `ttp obligation receipt o569`.

## State after run 5870 (2026-12-08 18:40 EST): READ THIS FIRST, it replaces the sections below where they differ

- User msg 4245 (18:06 EST 12-08) withdrew ten boxes for a customer: yyz2-b20u08, yyz2-c28u02, yyz2-c31u08,
  yyz2-d27u08, yyz2-c21u02, yyz2-d30u20, yyz2-b20u20, yyz2-d35u08, yyz2-d26u02, yyz2-c28u08. Nothing of ours
  starts on them again. Hosts left for this render: yyz2-c31u02 and yyz2-d30u08, when free.
- yyz2-d26u02: the chain had launched the on-box job there at 18:13 EST (pids 638132 638133 645834, folder
  /mnt/raid/smarton/fasth3-t1536, change ledger entry #8279). The harness refuses every ssh, scp and rsync to
  that box (open outage record with no `covers`), so I could not stop it. Coordinator update of 18:26 EST:
  make no further ssh try; task 1548 has the pids and ends them the moment ssh passes; nothing of ours needs
  copying from that box; a clean-up task removes the folder after the note `t1536: off yyz2-d26u02`.
  I did NOT write that note (no process list read). Do not write it without one. Ledger #8279 stays open
  until the folder is removed.
- The chain on blx04 is stopped and stays stopped (coordinator update of 18:26 EST): detach records
  `state/runs/5786/go1536.rc` and `state/runs/5870/go1536.rc` both ended (137, stopped by me).
  The markers of the yyz2-d26u02 try are in `/home/smarton/fasth3/data/t1536/old-d26u02/`; `started/` is empty.
  No forward was kept from that try (it was in set-up): the next render starts from forward 0 of task 1517.
- The wait: `bash tt-project/t1536/wake1536.sh` (= `go1536.sh --probe`): one read-only look, exit 0 when
  yyz2-c31u02 or yyz2-d30u08 reads free, 1 with one fixed line while neither does; the reason per host is in
  `/home/smarton/fasth3/data/t1536/go1536.probe.<alias>`. At 18:35 EST neither is free: yyz2-c31u02 has Quad
  #15372 run.sh and its free-boxes entry is not free (tray 4 PCIe fault, DIIM-916); yyz2-d30u08 has a run.sh
  process (Quad row busy).
- Chain changes of this run (go1536.sh, look1536.sh):
  - CAND is `yyz2-c31u02 yyz2-d30u08`; the ten boxes are refused whatever CAND or a marker says.
  - Task 1542 waits for the same two hosts with the same kind of chain (it tries yyz2-d30u08 first). So that
    the two never share a host: `claimed` reads other tasks' `/home/smarton/fasth3/data/t*/started/host`
    markers; the look counts any process under another task's `/mnt/raid/smarton/fasth3-t<N>` folder as
    otherref; after the second free look the chain starts a sleeping claim process on the host whose command
    line names ref1517.py (other chains' looks count it), waits 30 s, looks again and gives the claim back
    when another task shows (a tie goes to the other task); the job shell's command line names ref1517.py
    from launch; the claim is ended by its pid after the launch and ends by itself after an hour.
    Tested on blx04 with a stand-in for ssh (claim, visibility, unclaim) and by the probe on the real hosts.
    Not yet run for real on a host: read `go1536.log` for the lines `claim on ... given back` and `host:`.

### Exact next step on a wake where the probe passed

1. `ls /home/smarton/fasth3/data/t1536/started/` is empty (else read the markers first).
2. `ttp detach go1536 --resumable --idle-ok "waits on a free Beanfield CPU host (yyz2-c31u02 or yyz2-d30u08), then on the render there" -- bash tt-project/t1536/bean/go1536.sh`
3. Hand off `waiting`, light tier, `retry_when` `bash tt-project/t1536/probe1536.sh <the new go1536.rc>`.
4. After `started/fetched`: the read by RULE.txt (`sha256sum -c tt-project/t1536/RULE.txt.sha256` first), the
   `FIRST:` note, the answer (a) or (b), the clean-up of the host folder, the ledger close, and
   `ttp obligation receipt o569 "<evidence>"`.

## State (run 5786, 2026-12-08 14:40 EST)

- RULE.txt written before any render: sha256 9153278d05d335cb9b4922c69d989aba2bd43af2983e4730ba1c5ebbc812990f
  (also in RULE.txt.sha256). Never rewrite it.
- Host read 14:25-14:30 EST: of `machines.allowed` only yyz2-d26u02 reads free (Quad row free, boxok ok,
  occupancy free). blx04 is excluded by the spec; blx06 held by Quad; exabox closed to new FastH3 tasks until
  task 1516's byte match; yyz2-c28u02, yyz2-c28u08, yyz2-b20u20 serve sulphur's users; yyz2-c31u02 busy;
  yyz2-d30u08 busy with task 1469's render; yyz2-d35u08 busy with task 1495's render and timing cells.
- The route to every Beanfield host is down since about 14:27 EST (the workstation tunnel; `ssh yyz2-d26u02`:
  connection refused on 127.0.0.1:2254). Coordinator update 14:31 EST: no render on blx04, no login, key or
  tunnel, no blocked hand-off; prepare what needs no host, then wait model-free on the route.
- Nothing runs anywhere for this task yet. No ledger entry, no note to another project yet.

## Plan (files in this folder)

- `bean/job1536.sh`: the on-box job (venv, weights by read-only link from device lane 3's folder or a tokenless
  fetch, the 6-forward bf16 render at nice 19 on CPUs 16-31, 16 threads, resumes from forwardNN.pt).
- `bean/guard1536.sh`: writes the stop file when a foreign process holds a chip file in 3 looks.
- `bean/status1536.sh`: one read of the remote state.
- `bean/stage1536.sh`: builds the local stage `/home/smarton/fasth3/data/t1536/stage/fasth3-t1536` from task
  1446's staged folder (never run stage1446.sh: it deletes that folder).
- `bean/go1536.sh`: the model-free chain: route, free looks, owners told, ledger entry, stage, launch, one note
  per kept forward, fetch at DONE. Markers in `/home/smarton/fasth3/data/t1536/started/`.
- `probe1536.sh`: the `retry_when`.
- Box folder: `/mnt/raid/smarton/fasth3-t1536` on yyz2-d26u02; fetched clip:
  `/home/smarton/fasth3/data/t1536/ref-bf16-s42`.

## Exact next step

1. Route up (`ssh -o BatchMode=yes -o ConnectTimeout=10 yyz2-d26u02 true`): start the chain,
   `ttp detach go1536 --resumable --idle-ok "waits on the Beanfield route and the render" -- bash tt-project/t1536/bean/go1536.sh`.
2. When `/home/smarton/fasth3/data/t1536/started/fetched` exists: check RULE.txt's sha256, then the read
   (`read1536.sh`): bgshift1446.py on bf16 beside the float32 reference and device arm O, difference videos,
   first-frame rows; `ttp note "FIRST: ..."`; answer (a) pairs under `/home/smarton/fasth3/private/flash/` or (b).
3. Clean-up: remove `/mnt/raid/smarton/fasth3-t1536` on the box, close the ledger entry.

## State at 14:52 EST 12-08 (run 5786, hand-off `waiting`)

Done, with no host:
- `RULE.txt` (sha256 9153278d05d335cb9b4922c69d989aba2bd43af2983e4730ba1c5ebbc812990f, never rewritten).
- On-box scripts in `bean/`: `job1536.sh` (set-up once, then the rig; an empty `stop` file is an owner's pause: it does
  not start), `guard1536.sh` (writes a stop file with a line of text when a process that is not FastH3's holds a chip),
  `status1536.sh`, `look1536.sh` (the read-only free look, from /proc).
- Local stage built: `/home/smarton/fasth3/data/t1536/stage/fasth3-t1536` (91 files in its manifest). Task 1446's staged
  noise equals the noise forward 0 of task 1517 was made from, by tensor (`bean/cmpnoise1536.py`: condition, video and
  audio all `same`; the files differ only in their zip headers' inner names, which is why `cmp` parted at byte 27). The
  float32 reference's text state equals the one of forward 0 byte for byte.
- The chain `bean/go1536.sh` (model-free): waits for a free host with a route (yyz2-d26u02 first, then yyz2-d30u08,
  yyz2-d35u08; two free looks in a row), tells Quad, tt-buddy and sulphur, records the ledger entry
  (`/home/smarton/fasth3/data/t1536/started/ledger` holds its id), stages, starts the render, notes each kept forward,
  restarts after a yield, fetches to `/home/smarton/fasth3/data/t1536/ref-bf16-s42`, writes `started/fetched`.
  On failure `started/FAILED`, past a deadline (18 h for a host, 30 h for the render) `started/DEADLINE`.
  Its log: `/home/smarton/fasth3/data/t1536/go1536.log`; the last status: `go1536.status`.
- The wait: `bash tt-project/t1536/probe1536.sh <rc file of the chain>`.

The route: at 14:51 EST the loopback forward to yyz2-d26u02 (port 2254) still refused the connection. The chain waits
for it; no login, key or tunnel is made.

Exact next step (the wake that reads; standard tier):
1. `cat /home/smarton/fasth3/data/t1536/started/{host,FAILED,DEADLINE} 2>/dev/null; tail -n 20 /home/smarton/fasth3/data/t1536/go1536.log`.
   FAILED: read its reason and the job log, fix, remove the marker, start the chain again. DEADLINE: hand the wait back
   with the reason (no host free or no route), never blx04.
2. fetched: `sha256sum -c tt-project/t1536/RULE.txt.sha256`, then the read: frames to raw yuv with the one encode of
   task 1446, `tt-project/t1446/bgshift1446.py` on the bf16 clip beside the float32 reference
   (`/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42`) and device arm O
   (`/home/smarton/fasth3/data/t1517/out/flasho1517/flashO-ex4s-n107-f6-a-s42.mp4`), difference videos below the colour
   videos, 2x crops, sharpness of frames 0-24 and luma at frames 0, 8, 24, 96 (`tt-project/t1446/post1446.sh` has the
   steps; CPU work through `fasth3-cpu`).
3. `ttp note "FIRST: ..."` with answer (a) or (b) by RULE.txt. (a): pairs (bf16 CPU left, device right, labelled, about
   1280 px wide) in a new folder under `/home/smarton/fasth3/private/flash/`. (b): name the per-block read of forward 0
   as the next step; do not start it.
4. Clean-up: `ssh <host> rm -rf /mnt/raid/smarton/fasth3-t1536`, check it is gone and that no process of ours is left,
   then `ttp machines change close <id>`.

Open point for the hand-off: yyz2-d26u02 is also FastH3's device lane 3 (task 1528). The render takes CPUs 16-31 at
nice 19, away from the lane's CPUs (0,3,32,35,42-47,60-63), but timed cells there may still feel it.
