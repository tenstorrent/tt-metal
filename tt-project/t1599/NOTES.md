# t1599: f302 (om-f3-gbh02, OM-F3-GBH02, TYO2 serving box) as a preemptable FastH3 lane

Order o634 (user msgs 4346, 4379, 4386). Users first on this box. Times are EST (America/Toronto).

## State (01:42 EST 12-09, run 6045)

| cell | state |
| --- | --- |
| allowed | done: `ttp config FastH3 machines.allowed` names om-f3-gbh02 |
| exception | NOT in run 6045's Restrictions block (coordinator: refused twice on wording, resent 01:20 EST). No device is opened until a run's block shows the exception citing message id 4386 or 4379 |
| note | sent: note d65a4004a705ef5f to sulphur (text: note-sulphur-1.txt, questions a-e). At 01:28 EST still queued in FastH3's outbox (hourly limit), so sulphur has not seen it; no answer |
| setup | open: waits on sulphur's answer to (a), the folder. Nothing has been written on f302 |
| wrapper | written and tested here (submit1599.sh: parser on 12 status variants, gates against a stub broker in `/home/smarton/fasth3/data/t1599/test/lane`); not on the box; it submits nothing until `$T/ROUTE` is written from sulphur's answer to (c) |
| proof-clip | open: needs the exception in the run's block, an idle window and the set-up |
| ready | open |

No ledger entry yet: nothing was changed on the box (read-only reads under `ttp lock --shared om-f3-gbh02`).

## Box facts (read-only reads, 01:10-01:26 EST)

- 32 CPUs, 566 G RAM, 32 chips; `/` 107 G free; `/mnt/sulphur` 7.0 T, 5.5 T free, owner ubuntu. `/mnt/sulphur/fasth3`
  does not exist: the folder asked for in (a), up to 250 G.
- Tools: `/usr/local/bin/tt-device-mcp`, `/usr/local/bin/uv`, `/usr/bin/python3.10`, git, rsync.
- Broker: the serving worker itself is the RUNNING preemptable broker job (owner `ltx-host`, job 698, `[PREEMPTABLE 25min]`).
  A device job of ours therefore preempts the worker: only in an idle window, short, and by sulphur's route.
- `ttp occupancy om-f3-gbh02 --step test` says "free - may run / no source registered for this box": ttp has no
  stream-hold source here. The stream-hold check must come from sulphur (answer c).
- Sulphur's yield tooling on the box (read-only for us): `/home/ubuntu/.cache/sulphur-yield/{yield_submit.py,yield_guard.py}`,
  used with `--box f302`. `yield_submit.py --box f302 -- tt-device-mcp run-bg [opts] '<cmd>'` wraps the job in the guard:
  it reads the box's ltx-server queue before start (exit 75 while a user or canary job is queued or running), polls the
  broker queue every 0.5 s and, when a non-standby ltx-host job is QUEUED, creates the stop file named in `TTP_YIELD_FILE`,
  then signals. A standby worker carries `LTXSERVER_WORKER_STANDBY=1`. Their server-queue read uses their worker token:
  never read it ourselves; use their tooling only if they say so.
- Sulphur's weights: `/mnt/sulphur/srv/models/hyperflow-flash/{fl2va_bf16,ref2va_bf16}`, `/mnt/sulphur/models/minimax-h3`,
  `/mnt/sulphur/models/hyperflow`, `/mnt/sulphur/models/lightx2v-h3-turbo`; caches `/mnt/sulphur/tt_dit_cache`,
  `/mnt/sulphur/tt-metal-cache`; serving trees `/mnt/sulphur/tt-metal-ltx-rt{,-b,-x}`.
- Broker interface: `tt-device-mcp status [-j ID]`; `run-bg [-w DIR] [-t S] [--preemptable] '<one cmd string>'` prints `Job N`.
  Status fixtures for the parser test: `/home/smarton/fasth3/data/t1599/fx/{blx04,f302}.status.txt`.

## Scripts (tt-project/t1599/)

- `box1599.sh` (box side, CPU and disk only): venv, import check, weight links or fetch, sha256 checks.
- `job1599.sh` (box side, the broker job's command): budget 150..570 s, ends 0 on SIGTERM and on the stop file of
  sulphur's guard (`TTP_YIELD_FILE`), 32-chip count before anything opens, one job at a time (`job.lock`).
- `submit1599.sh` (box side, step 5): modes `parse`, `check`, `submit`, `status`. Submits only when the broker shows
  just the preemptable ltx-host worker (or nothing) RUNNING, nothing QUEUED, no FastH3 job of ours, and the hold check
  of `$T/ROUTE` passes; always `--preemptable`, `-t` at most 600; exit 75 otherwise. Without `$T/ROUTE` (written only
  after sulphur's answer to c) it submits nothing.
- `stage1599.sh` (blx04 side, CPU and disk only): modes lane, small, build, tree, box, weights-fetch, more-fetch, adapters,
  route. Refuses (exit 75) without `tt-project/t1599/LANE`, the one-line file with the folder from sulphur's answer to (a).
  The driver staged as `in/drive_flash.py` is `t1593/drive_flash1593.py` unchanged (nothing in it names a box).
- `cmp1599.py`: the proof clip's record beside the blx04 twin (hashes equal or not, seconds rows).
- `send1599.sh` (blx04 side, the sender, one short call per step, no loop): `check`, `submit <tag> <budget> <label>`,
  `wait` (a retry_when probe), `after` (WORKER_BACK / WORKER_WAITS / WORKER_NOT_BACK), `rows <label>` (record beside the
  twin -> `/home/smarton/fasth3/data/t1599/ROWS.txt` with ROW, RECONCILE, GAP, CMP and BYTES_EQUAL or BYTES_DIFFER),
  `ready` (fills `READY.tmpl`, puts READY in the lane folder). Refuses (exit 75) without `tt-project/t1599/LANE`.
  The rows and READY text steps were tested here on the twin record (`/home/smarton/fasth3/data/t1599/test/rows`).
- `READY.tmpl`: the marker's text (folder, commit, staged markers, weights, route, proof rows, how to send a job, rules).
- `wake1599.sh`: the retry_when probe of the wait (exit 0 once sulphur replied naming the note or the re-ask, or once the
  note has been filed for 30 minutes with no reply and no re-ask is sent yet; state in `/home/smarton/fasth3/data/t1599/`).
- `note-sulphur-2.txt`: the text of the one re-ask, ready to send.
- All local files are written. Nothing is left to write before sulphur's answer.

## Set-up plan once (a) is answered

Tree ltx-rt ba296b215de653fbed0076d0a75e3e1915e176db; build copied from blx04 `/home/smarton/fasth3/data/builds/f1d42f712847`
(no compile on the box); venv by uv with `t1452/req1452.txt`; import check `t1452/imp1452.py`. Weights by link where (b)
allows, else public Hugging Face with no token; sha256 against blx04's lists (`/home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16`,
`/home/smarton/models/minimax-h3/SHA256SUMS`, adapters list by printf). Cache leaves: (1) copy sulphur's from
`/mnt/sulphur/tt_dit_cache` into our folder if they say yes and names match, (2) rsync from blx04 if the link is fast,
(3) build on the box in device jobs of at most 570 s. Each step recorded with `ttp machines change add om-f3-gbh02 ...`.

## Proof clip

Flash 10 s first + last, seed 44: plan `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44`, clip `ex4s-n243-f6-e-s44`.
blx04 twin: job 366, `/home/smarton/fasth3/data/t1526/out/flashon-b21574/flashon-b21574-ex4s-n243-f6-e-s44.json`
(latent_sha256 9e4ba95f7a2ecf18..., frames_sha256 0b9816e082610250..., encoder 1.45 s, denoise 13.99 s, forward 2.234 s,
VAE 1.43 s, call 17.186 s at host load 44.8).

## Exact next step

1. `tt-project/t1599/wake1599.sh` says why the run woke. At 01:38 EST the note (and the coordinator's announcing note
   5e00ac2ee2712171) was still queued in FastH3's outbox (hourly limit). If it says the re-ask is due:
   `ttp note --to sulphur "$(cat tt-project/t1599/note-sulphur-2.txt)"`, write the printed id to
   `/home/smarton/fasth3/data/t1599/reask.id`, hand off waiting on `wake1599.sh` again. Only one re-ask.
2. With (a): write `tt-project/t1599/LANE`, stage (small, build, tree, venv, check, weights), ledger entries.
3. With (c): write `$T/ROUTE` on the box (`route=yield` or `route=broker` + `hold=<their check>`).
4. Only in a run whose Restrictions block shows the 4386/4379 exception, in an idle window, after telling sulphur:
   `send1599.sh check`, `send1599.sh submit p1 570 flashon-f302` (the first job may end STOPPED while cache leaves
   build: send it again in the next idle window), hand off waiting on `send1599.sh wait`, then `send1599.sh after`
   (tell sulphur the job ended; WORKER_NOT_BACK: tell sulphur at once), `send1599.sh rows flashon-f302`,
   `send1599.sh ready`, `ttp note "READY: f302 <lane>/READY <bytes equal or not>"`, `ttp obligation receipt o634`.
