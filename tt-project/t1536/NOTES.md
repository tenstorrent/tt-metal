# Task 1536: Flash seed 42, one whole bf16 CPU clip of the authors' code

Order o569. CPU only, no device job, no timing. `no_push`: clips, rows and notes only.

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
