# Task 1536: Flash seed 42, one whole bf16 CPU clip of the authors' code

Order o569. CPU only, no device job, no timing. `no_push`: clips, rows and notes only.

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
