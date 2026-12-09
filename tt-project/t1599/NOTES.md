# t1599: f302 (om-f3-gbh02, OM-F3-GBH02, TYO2 serving box) as a preemptable FastH3 lane

Order o634 (user msgs 4346, 4379, 4386). Users first on this box. Times are EST (America/Toronto).

## State (02:31 EST 12-09, run 6088)

| cell | state |
| --- | --- |
| allowed | done: `ttp config FastH3 machines.allowed` names om-f3-gbh02 |
| exception | present: run 6058's Restrictions block shows the message-id-4386 exception (a permitted device job may run on a serving box of the machine list "as long as it's not actively serving", a set-up task's proof clip too). The proof clip still needs an idle window |
| note | sent: note d65a4004a705ef5f to sulphur (text: note-sulphur-1.txt, questions a-e); `ttp note --status` at 02:29 EST: delivered (sulphur's daemon read it), no reply after 30 minutes. The one re-ask is sent (run 6088, 02:30 EST): note 7d1c73a5e09422e2 (text: note-sulphur-2.txt), queued in FastH3's outbox behind the hourly limit; its id is in `/home/smarton/fasth3/data/t1599/reask.id`. No further re-ask. Wait: `tt-project/t1599/wake1599.sh` (passes only on a reply from sulphur naming either note) |
| setup | open: waits on sulphur's answer to (a), the folder. Nothing has been written on f302. The small stage is ready on blx04 (`stage1599.sh prep`: `/home/smarton/fasth3/data/t1599/stage`, 256 M, tree ba296b215de6, 13 files in SHA256SUMS.small) |
| wrapper | written and tested here (submit1599.sh: parser on 12 status variants, gates against a stub broker in `/home/smarton/fasth3/data/t1599/test/lane`); not on the box; it submits nothing until `$T/ROUTE` is written from sulphur's answer to (c) |
| proof-clip | open: needs the set-up and an idle window. Coordinator update 01:50 EST: f302 is actively serving (18 user H3 jobs queued on f202 and f302 since 01:12 EST, sulphur note e7ea897db0b48140): no device open until that batch has drained and the box shows no user job or stream |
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

## Run 6058 findings (01:45-01:55 EST)

- Idle signal: sulphur's own check on the box, `python3 /home/sulphur/ltx-server/deploy/host/ltx-idle-check` (keyless,
  read-only read of `http://127.0.0.1:19090/health`; exit 0 "idle: no stream hold, no job running or pending" only when
  stream_held is false, jobs_running 0, queue_depth 0 and peer_busy empty; exit 1 busy). At 01:47 EST it said
  "busy: 2 job(s) running, 3 pending" while the broker listed only job 698 (ltx-host, preemptable) RUNNING and nothing
  QUEUED: the broker list alone is NOT the idle signal. Our pick for `$T/ROUTE`: `hold=python3
  /home/sulphur/ltx-server/deploy/host/ltx-idle-check` (submit1599.sh's gate runs it with `timeout 60`, rc 0 = go, and
  then still parses the broker list). The re-ask text proposes it.
- `yield_submit.py`'s TYO2 tuple is ("f101","f102","f201","f202"): f302 is not in it, so its guard takes only
  `--step-wait` there. Which entry to use is sulphur's answer to (c).
- Cache leaves: sulphur's caches on the box (`/mnt/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/...`,
  `/mnt/sulphur/srv/tt_dit_cache/{minimax-h3,minimax-h3-v1}/minimax-h3/...`) hold
  `text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP` (50 G) and
  `audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32` under our leaf names (only the model
  folder prefix differs: ours is `minimax-h3/`). Their vae_decoder, vae_encoder and vision_tower leaves carry other hash
  suffixes (ours rebuild, small). The Flash transformer leaf `transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9`
  (38 G) was not seen there. With a yes to (b): copy the text-encoder and audio leaves on the box's own disk into
  `$T/cache/dit/minimax-h3/` (saves one 570 s device job that would preempt serving); the rest builds in device jobs.
- Fixed: job1599.sh's `env -i` line lacked `TT_METAL_KERNEL_PATH=$W` (t1593's job failed without it: "Kernel file
  models/tt_dit/layers/kernels/aa_snake_reader.cpp doesn't exist in any of the searched paths"; the build copy has no
  models/).
- New: `stage1599.sh prep` builds the small stage on blx04 with no LANE and no ssh; `small` calls it, then copies.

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

1. The hand-off's `retry_when` is `tt-project/t1599/wake1599.sh`: with `reask.id` written it passes only when sulphur
   replied naming note d65a4004a705ef5f or the re-ask 7d1c73a5e09422e2. Both are sent; no further re-ask (the spec allows
   one). The reply arrives in the woken run's context as data. If sulphur stays silent, what holds the lane is its answer
   to (a), the folder; asked: the serving project sulphur, twice (and announced by the coordinator's note 5e00ac2ee2712171).
2. With (a): write `tt-project/t1599/LANE`, stage (small, build, tree, venv, check, weights), ledger entries.
3. With (c): `stage1599.sh route <broker|yield> <hold check>` writes `$T/ROUTE`; with no other word from sulphur the hold
   check is `python3 /home/sulphur/ltx-server/deploy/host/ltx-idle-check`.
4. Only in an idle window (the idle check exits 0 and the broker gate says GO; the 01:12 EST batch of 18 user jobs has
   drained), after telling sulphur:
   `send1599.sh check`, `send1599.sh submit p1 570 flashon-f302` (the first job may end STOPPED while cache leaves
   build: send it again in the next idle window), hand off waiting on `send1599.sh wait`, then `send1599.sh after`
   (tell sulphur the job ended; WORKER_NOT_BACK: tell sulphur at once), `send1599.sh rows flashon-f302`,
   `send1599.sh ready`, `ttp note "READY: f302 <lane>/READY <bytes equal or not>"`, `ttp obligation receipt o634`.
