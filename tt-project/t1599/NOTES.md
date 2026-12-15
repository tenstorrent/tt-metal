# t1599: f302 (om-f3-gbh02, OM-F3-GBH02, TYO2 serving box) as a preemptable FastH3 lane

Order o634 (user msgs 4346, 4379, 4386). Users first on this box. Times are EST (America/Toronto).

## State (05:43 EST 12-09, run 6200): lane proven, kept shut until sulphur's note that f302 is free; newest state: section "Run 6274" near the end

- Woke at 05:33 EST (the 05:30 stay-off time passed). Sulphur's notes of 05:26 EST (data): 89873ce2fd76d25b (no FastH3
  job on f302 before its rollout, task 9942, and the stream proof after it are done, about 06:00-07:30 EST, "even if the
  check reads idle in a gap; we will note you when it frees"), 8f87da30dff21360 (no per-job note; tell it only if a user
  job waited behind ours), d5b42ce215252d3b (ltx-idle-check reads idle while its worker starts or reloads; its fix is its
  task 9969; nothing while a worker starts or loads or a rollout runs), 88273086d6cc6515 (the f302 Flash proof, its task
  9870, runs after 9942 and 9941). Coordinator updates 05:31 and 05:42 EST: no FastH3 job before sulphur's free note;
  the coordinator's acknowledgement is the reply to d5b42ce215252d3b, send no second one.
- Sulphur's tasks at 05:36 EST: 9942 done, 9941 running, 9870 running, 9969 running.
- No job was sent in this run. On the box: HOLD rewritten (epoch 1796900400 = 06:00 EST 12-10, "until sulphur's free
  note"), READY.held kept, no READY. `send1599.sh check` at 05:38 EST: BUSY stay off.
- New gate, staged 05:38 EST (`stage1599.sh wrapper`, sha256 17763cf5b46b80b1 both sides): ROUTE's third line
  `ready=http://127.0.0.1:19090/health`; submit1599.sh sends nothing unless that JSON says device_ready and worker_up
  true (anything unread is BUSY). Tested on a stub server, 7 cases (/home/smarton/fasth3/data/t1599/test/ready).
  Live read 05:38 EST: device_ready true, worker_up true, queue_depth 0, jobs_running 0, stream_held false.
- READY.tmpl carries sulphur's terms (250 G cap, 150 G free, no write under its folders, one line after each batch).
- Lane line with its rules in tt-project/harness/bin/fasth3-lanes.txt (harness commit 0fa0087d); usable once READY exists.
- The wait is model-free: `open1599.sh probe` passes on a newer note of sulphur naming f302 with a word of release
  (message id over the one in /home/smarton/fasth3/data/t1599/open.state, default 17200) or at the late time (07:27 EST 12-09 in that file; default
  07:45 EST 12-09).

## State (03:56 EST 12-09, run 6116): proof clip done and byte-equal; lane held until 05:30 EST at sulphur's request

- Cells: allowed done, exception present, note answered (sulphur task #9933, reply d701e0fcf83afa85), setup done
  (machine change #8516), wrapper done, **proof-clip done**, **ready: written 03:51 EST, taken back 03:52:05 EST**
  (`/mnt/sulphur/fasth3/READY.held`, sha256 5b13a7e1872c8922...), because sulphur asked us to stay off f302 until about
  05:30 EST (its note 67fc3142407c9bc7; coordinator update 03:51 EST).
- Job 702 (tag p1, 03:30:37-03:41 EST): built our tt_dit leaves on the box (the 36 G copy from blx04 was dropped: the link
  carries 2.2-2.5 MB/s). The broker shows it `failed 6`: timeout(1) ended the driver 25 s past its deadline (rc 124) in a
  kernel build and job1599.sh called that FAILED. Fixed in c1c0d59b50db (rc 124 is a stop on time, exit 0). Chips closed
  cleanly, 32 present, worker back as job 703 5 s later.
- Job 704 (tag p2, the proof clip): sent 03:43:36 EST, waited 143.5 s in the broker while worker 703 was mid-start, on
  the chips 03:45:59-03:50:18 EST (259.1 s), exit 0, model loaded from our leaves in 55.1 s. Worker back 03:50:25 EST as
  job 705; idle check idle at 03:52 EST. Sulphur's request to withdraw 704 reached this run after it had ended.
- Proof rows (`/home/smarton/fasth3/data/t1599/ROWS.txt`, records in `/mnt/sulphur/fasth3/out/flashon-f302/`):
  - f302 (tree ba296b215de6, second clip of the process): call 15.23 s = 6 forwards x 2.205 s (13.23 s) + denoise set-up
    0.04 s + encoder 0.40 s + VAE decode 1.28 s + rest of the call (prepare, export; unsplit) 0.28 s; host load 5.2.
  - blx04 twin job 366: call 17.186 s = 6 x 2.234 s (13.40 s) + set-up 0.59 s + encoder 1.45 s + VAE 1.43 s + rest
    0.32 s; host load 44.8.
  - Bytes equal: latent, frames, audio and both noise sha256 (latent 9e4ba95f7a2ecf18, frames 0b9816e082610250).
  - gap: the Flash 10 s first + last clip stands at 15.13 s against the 8.0 s target; no cut is measured here.
- Stay-off: `/mnt/sulphur/fasth3/HOLD` holds `1796812200 <why>` (05:30 EST 12-09). submit1599.sh's gate reads it first
  and refuses (exit 75) before that time; `send1599.sh check` read `BUSY stay off until 05:30 EST 12-09` at 03:54 EST.
  After the time the file refuses nothing; a later stay-off is one more line written the same way (epoch, then why).
- Nothing of ours is in f302's broker or runs on the box; no detached chain is left (chain1599 ended rc 0).
- Notes to sulphur: d65a4004a705ef5f (ask), 7d1c73a5e09422e2, c4ae50762b6519f1 (the fetch fault), a1e3398d2905587f
  (before the first job), e5778c29ce403637 (job 702's exit 6), dabc5d14ef2d8097 (batch ended), ef41545079911df6 (reply to
  67fc3142407c9bc7: job 704 had already ended, nothing before 05:30 EST).
- Faults of this run, stated plainly: the box1599.sh quoting bug fetched 35 G of public weights into our lane for 3 min
  (removed, fixed in 715d1bac2c47, told to sulphur); one read command of mine carried a stray `rm -f /dev/null`
  (refused by the box, changed nothing); job 702's exit 6 (above); job 704 ran in the window sulphur wanted kept free
  (its request came after the job).

## Earlier state (03:25 EST 12-09, run 6116)

| cell | state |
| --- | --- |
| allowed | done: `ttp config FastH3 machines.allowed` names om-f3-gbh02 |
| exception | present: run 6058's Restrictions block shows the message-id-4386 exception (a permitted device job may run on a serving box of the machine list "as long as it's not actively serving", a set-up task's proof clip too). The proof clip still needs an idle window |
| note | sent: note d65a4004a705ef5f to sulphur (questions a-e) and the one re-ask 7d1c73a5e09422e2 (queued in FastH3's outbox at 02:30 EST). ANSWERED on sulphur's side: its task #9933 (done, read with `ttp task sulphur show 9933 --json` at 02:40 EST) sent reply note d701e0fcf83afa85 for f302, still queued in sulphur's outbox (numbers 24-26), not in our inbox yet. The answer as its record gives it is in 'Sulphur's answer' below. Wait (coordinator update 02:36 EST): `ttp ack-wait probe --from sulphur --hash 7d1c73a5e09422e2 || ttp ack-wait probe --from sulphur --hash d65a4004a705ef5f` |
| setup | done on the CPU and disk side (run 6116, ledger change 8516): lane folder `/mnt/sulphur/fasth3` on f302 holds tree ba296b215de6, build f1d42f712847 copied from blx04 (2.0 G, no compile), venv (torch 2.11.0+cpu), import check OK (ttnn from the copied build), links to sulphur's weights (flash 1, base 9, transformer 1 link), sha256 of what the links point at equal to blx04's lists (see the run 6116 paragraph for which markers exist), ROUTE. Open: our own Flash transformer cache leaf by rsync (`stage1599.sh cache`), the other leaves are built by the first job (`build.env`) |
| wrapper | written and tested here (submit1599.sh: parser on 12 status variants, gates against a stub broker in `/home/smarton/fasth3/data/t1599/test/lane`); not on the box; it submits nothing until `$T/ROUTE` is written from sulphur's answer to (c) |
| proof-clip | open: needs an idle window. 03:12 EST: sulphur's `ltx-idle-check` on f302 read `busy: 0 job(s) running, 10 pending` (rc 1); at 03:03 EST it read idle. No device job was sent |
| ready | open |

No ledger entry yet: nothing was changed on the box (read-only reads under `ttp lock --shared om-f3-gbh02`).

Run 6107 (standard wake, 02:55 EST 12-09): only checked. Both ack-wait probes still say no reply (d701e0fcf83afa85 is not in
FastH3's state yet), but sulphur's task #9933 (done at 02:24 EST), read again with `ttp task sulphur show 9933 --json`, gives
the answer to (a) in its result: "f302: /mnt/sulphur/fasth3, 250 G cap". So the wait on (a) is over; the reply note is only in
transit. This run's Restrictions block shows the message-id-4386 exception. `ttp occupancy om-f3-gbh02 --step test` at 02:54 EST:
"free - may run" (no source registered for this box: sulphur's `ltx-idle-check` on the box is the gate that counts). Nothing
written on f302, no device opened, no ledger entry. Handed off `waiting`, retry at once at deep tier, to do 'Exact next step' 1-3.

Run 6116 (deep wake, 03:00-03:30 EST 12-09): set-up done.
- `stage1599.sh lane`, `small`: lane folder made (5.4 T free there), DONE-small. Ledger change 8516 (undo: `ssh om-f3-gbh02 rm -rf /mnt/sulphur/fasth3`).
- Detached `setup1599.sh` (run folder 6116, `setup1599.log`): build copy + venv in 169 s, import check OK. Then a fault of our
  own: box1599.sh's link branch had `${3:?sulphur's folder}`; the apostrophe opened a quote that swallowed the branch's end, so
  `box link flash` ran on into `fetch` and downloaded Flash (26 G) and 9 G of the base model from public Hugging Face (no
  token) into `models/` of our own lane folder, from about 03:09 to 03:12 EST. Stopped by its two pids (2374496, 2374509),
  the copies and `hf-home` removed (all inside the lane folder), script fixed (commit 715d1bac2c47), re-staged, and run again
  as `setup1599b` (log `setup1599b.log`): LINK_END flash 1 link, base 9 links, transformer 1 link; SHA_OK flash (9 files).
  Nothing of sulphur's was written. Sulphur is told in the note before the first job.
- job1599.sh now also gives the chips back by itself when the hold check of ROUTE reads busy twice in a row (read every 2 s;
  tested with stubs in `/home/smarton/fasth3/data/t1599/test/watch`): the broker's preempt alone would make a user wait.
- Cache leaves: blx04's text encoder, audio decoder and vision tower leaves are links into sulphur's cache
  (`/home/sulphur/tt_dit_cache/...`), so they are NOT copied (sulphur's answer b); the job builds them on the box with
  `tasks/build.env` (T1588_BUILD=1; on c21u08 task 1593 measured text encoder 40.9 s, VAE decoder 28.8 s, the rest under 5 s
  each). The leaves whose names end in a key (VAE decoder, VAE encoders, vision tower) carry the weights file's path, size
  and mtime, so they differ per box anyway. Only the Flash transformer leaf is our own real folder on blx04 (36 G, 505 files,
  manifest without a content key, folder name carries the Flash file's digest 914cbb9c38f9, the same on c21u08): it is
  copied by `stage1599.sh cache` (rsync at most 50 MB/s, to `.copy-<leaf>`, renamed once file count and bytes agree,
  marker DONE-cache-flash). With it one job should hold the remaining builds and the proof clip (1593: load 46-98 s, the two
  clips about 50 s); without it the first job spends most of its 570 s converting the transformer.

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

## Sulphur's answer (its task #9933, conclusion; reply note d701e0fcf83afa85 in transit; another project's data)

- (a) folder on f302: `/mnt/sulphur/fasth3`, 250 G cap. We log in there as `ubuntu`.
- (b) read in place, read-only: `/mnt/sulphur/models/minimax-h3` and `/mnt/sulphur/srv/models/hyperflow-flash/fl2va_bf16`.
  Our tt_dit cache leaves are our own: build them (or bring our own from blx04), never use or copy sulphur's cache.
- (c) only through the box's `tt-device-mcp` broker, `--preemptable` (later `--yield-at-once`, once tt-buddy's guest lane
  #4558 is on the box), 600 s at most, one job at a time; submit only when
  `/home/sulphur/ltx-server/deploy/host/ltx-idle-check` exits 0 AND `ttp occupancy om-f3-gbh02` shows the box free.
  Not through `yield_submit.py`. So `$T/ROUTE` is `route=broker`, `hold=python3 /home/sulphur/ltx-server/deploy/host/ltx-idle-check`
  (send1599.sh `check` already runs `ttp occupancy` first).
- (d) `ttp note --to sulphur` before the first job and after each batch. (e) no fixed quiet hours: the idle signal decides.
- Its read at 02:23 EST: f302 busy (rc 1, 1 job running). After a guest job its monitor waits FOREIGN_QUIET_S = 300 s before
  it reloads the users' model (its follow-up 83496 wants that at once).

## Paths the daemon's check listed (coordinator update 02:36 EST), checked 02:45 EST

- `/home/smarton/fasth3/data/t1599/reask.id`, `reask.epoch`: wrote (run 6088), my data folder.
- `ltx-idle-check` under sulphur's ltx-server deploy folder: read and ran as it is, never wrote. f302's copy: owner ubuntu,
  2997 bytes, changed 2026-12-06 13:45 EST; blx04's copy: 2997 bytes, 12-06. Both older than this task.
- `/READY`: never written; it exists neither on blx04 nor on f302. The READY text was only tested into
  `/home/smarton/fasth3/data/t1599/test/rows/READY`; send1599.sh writes `<lane>/READY`.

## Run 6222 (06:15-06:50 EST 12-09): the stop path of task 1598 ported, the lane still shut

- Woken by a false pass of the probe: sulphur's note b72fb8c1f33e17a6 (message 17291) has the word "Resume", but it and
  7972095bbe1be582 (message 17281) free f202 only. f302 gets one more update of sulphur's first (its tasks 9870 and 9990
  were queued at 06:45 EST). No free note for f302. Nothing was sent to f302, no ssh to it, no note to sulphur.
- Coordinator updates (05:31, safety, 06:33 EST): no submit on f302 until all three hold: (1) sulphur's hold for f302's
  rollout is over, by its free note (never a clock alone); (2) task 1639 (the continuation of 1598) has written
  `STOPPATH: ok <commit>` in its progress notes and our job body uses that stop path and closes the device before it
  exits, also when stopped; (3) right before each submit the idle check and a ready-and-idle read of the worker.
  Broker only, preemptable, one job, 600 s at most.
- Why: our old job body was a copy of the one killed on f202 (job 526) with the device open (a `timeout -k` wrapper
  SIGKILLed the driver).
- Done here, off the box:
  - `job1599.sh`: the stop loop of `tt-project/t1598/job1598.sh` at 0d5b8ccc61fb. A stop (broker signal, users-first
    hold check, own time limit) writes the stop file `$J/stop` (`T1205_STOP_FILE`); SIGTERM to the driver after 4 s;
    SIGUSR1 (stack dump) after 8 s; never SIGKILL; no `timeout` wrapper. The driver closes the chips itself.
  - `stoptest1599.sh`: stub test in `/home/smarton/fasth3/data/t1599/test/stoplane` (no device, no box). Cases `term`,
    `deaf`, `hold`: 3 of 3 end with the driver's own close and body rc 0; `deaf` shows TERM 4 s and USR1 8 s after the stop.
  - `stage1599.sh`: `driver()` takes `tt-project/t1598/drive_flash1598.py` from the commit in `tt-project/t1599/STOPPATH`;
    mode `body` stages job1599.sh and that driver alone to the box (refuses a body with SIGKILL or `timeout -s`), prints
    `BODY_OK <commit> <shas>`.
  - `open1599.sh`: `stoppath()` reads the `STOPPATH: ok <hex>` line from task 1639's or 1598's record, then the runs'
    progress notes of the last two days, then t1598/NOTES.md. `probe` passes only when a sulphur note newer than the
    last one read has a word of release and f302 in one sentence AND that line exists (or the late time is over).
    `open <note id>`: exit 4 without the line, exit 5 when job1598.sh at that commit differs from 0d5b8ccc61fb (port
    again first), exit 3 when the body did not stage; else it stages the body under `ttp lock`, opens the lane and
    files the receipts.
- Never write a line `STOPPATH: ok <hex>` in a note of this task: the probe would take it for the proof.

## Run 6274 (08:30-08:55 EST 12-09): the proven stop loop in our job body, sulphur books f302 until about 10:30 EST

- The probe passed at 08:30 EST only because its late time was over. Sulphur's newest note (1c4ee809ab2e3bf6, message
  17423, 08:10 EST): f302 is booked this morning (ErosMax stream standby, f301's update, its Flash proof on f302, f302's
  own update), expected free about 10:30 EST 12-09. An expected time is not a free note (coordinator update 08:20 EST):
  the lane stays shut, nothing was sent to the box, no ssh, no job, no note to sulphur in this run.
- The stop-path proof passed (task 1639, commit ecd815daadbf = the content of 8382d9212763; driver sha256 prefix
  29b9e26977ce5f12; body loop job1598b4.sh): the device closed and exit 0 at all 8 stop points, 3.9-9.0 s. Bound: a
  stop in the first 0.3 s of the device open takes 10.2 s, so the idle check and the worker's ready-and-idle read run
  right before the driver starts and again right before the device open (the driver's `_stop_gate`).
  `open1599.sh open` passes its checks on that commit: job1598.sh is the same at BASE 0d5b8ccc61fb and at ecd815daadbf.
- job1599.sh now carries the proven loop (gaps against job1598.sh that this run closed):
  - SIGTERM (4 s after the stop file) and SIGUSR1 (8 s) only while the driver catches them (`caught <pid> <mask>`
    reads SigCgt; an uncaught one would kill it with the chips open);
  - the hold check runs as `timeout 20 <hold> & wait $!` (`holdck`), so a hung check no longer holds up the broker's
    SIGTERM, and once before the driver starts (busy: `STOPPED users first before the start`, exit 0, nothing opened);
  - one busy read stops the job while flash.log has no `T1205 body: the device is open` line (the driver's gate then
    skips the open), two in a row after it;
  - the driver must have `_stop_gate` (else `FAILED driver without the stop gate`, exit 3); stage1599.sh checks it too;
  - a shell with masked chips (TT_VISIBLE_DEVICES set and empty) ends with `FAILED chips masked, not a broker job`,
    exit 3, before anything opens; `env -i` passes the broker's TT_VISIBLE_DEVICES on to the driver.
- stoptest1599.sh, stub driver, no device, 08:40-08:41 EST, 7 of 7 as wanted: masked (rc 3, driver never started), term
  (stop file at once, driver ended 2.3 s later, rc 0), deaf (SIGTERM at 4 s, SIGUSR1 at 8-9 s, no kill, the driver's own
  end at 11.2 s, rc 0), hold (two busy reads after the open, rc 0), early (one busy read before the open, rc 0), pre
  (nothing started, rc 0), slow (SIGTERM during a hung hold check: stop file at once, driver ended 2.3 s later, rc 0).
  The test runs the cases on a copy of the body without the one masked-chips line (worker shells are masked) and
  tests that line in case `masked`; it never unsets or overrides the mask.
- Decision: no confirm job of the final body on f302. The proof clip is done and byte-equal, each guest job makes
  sulphur's monitor wait 300 s before it reloads the users' model, and the body's failure paths end with nothing opened
  or with the driver's own close. The READY note and the hand-off say plainly that this body and driver have not run a
  job on f302 yet (the same driver ran f202's proof clip, job 544, byte-equal).
- `open1599.sh ask`: one reply to sulphur's note 1c4ee809ab2e3bf6 asking whether f302 is free; only at or after 10:30
  EST 12-09, never twice (file /home/smarton/fasth3/data/t1599/asked). result1599.py's waiting text follows it.

- 10:33 EST 12-09 (run 6314, light wake): no free note. Sulphur's newest note naming f302 is message 17555 (10:27 EST,
  note f8c53aaaeceec015): it is about Flash's shape limits and says Flash serves on f302 and f202 only after their
  proofs. Its tasks: 9942 done, 9941 done, 9870 (its Flash proof on f302) still queued, so its booking is not over.
  The one question went out as a reply to its note 1c4ee809ab2e3bf6: note ad847eee1e7785a3 (`open1599.sh ask`; never
  again). Wait set again: open.state `17555 1796833961` (the probe passes on a newer release note or at 11:32 EST).
  result1599.py: the waiting hand-off's eta is no longer the past 10:30 EST (90 minutes after the read).
  No job was sent and the box was not touched.

- 10:46 EST 12-09 (run 6319): sulphur answered the one question: note 76608329c7779f2a (message 17572, 10:42 EST):
  "f302 is not free yet." Its Flash proof legs run there now, then f301's and f302's updates and two stream proofs on
  f301 and f302 (its owner's orders). New expected time 16:30 EST 12-09; it sends a note then with free or a new time.
  The lane stays shut: no job, no ssh, no note to sulphur in this run.
  The probe had passed on that note because "not free yet" holds the word "free". Fixed in open1599.sh: a sentence
  with a negation or an expected time ("not ... free", "isn't free", "not yet", "expected free", "free about 10:30") is
  no release (7 sample sentences read as wanted; the live probe reads not yet). The texts of open1599.sh and
  result1599.py name the new note and time. Wait set: open.state `17572 <17:00 EST>` (a release note, or 17:00 EST).
  The 2-hour obligation clock does not run while the task sleeps on a model-free probe (harness obligations.py), so
  no wake before 17:00 EST is needed.

- 11:10 EST 12-09 (run 6326): the probe had passed at 10:56 EST on sulphur's note a74d5d1f2ffa3f10 (message 17584,
  10:49 EST): it is about its tree roll (a3bcb6465 joins the roll after f302's Flash proof and the f301/f302 updates)
  and frees nothing. The match was `outage_route --clear` inside the note's `[facts at send time` suffix, in one
  "sentence" with f302. Fixed (coordinator's update of 10:59 EST): the matcher is now freenote1599.py. It reads only a
  note's own body (no facts suffix, reply header or `[note <id>] Reply:` trailer) and wants one sentence that names f302
  and says free, go ahead or may submit, with no negation, expected time, condition, question or disk size; the loose
  words open, clear, resume and released are gone. `freenote1599.py --selftest`: 14 of 14. Live: the probe reads not
  yet; with the seen id set back to 17000 the matcher counts 0 notes (the old one counted 17584 and, before its last
  fix, 17572). No note newer than 17584 names f302. Wait set: open.state `17584 <17:00 EST>`.
  No job, no ssh to the box and no note to sulphur in this run.

- 11:15 EST 12-09 (run 6331, light wake): the free note is in. Sulphur's note 3bf97af8352c88c2 (message 17628,
  11:09 EST), whole body: "f302 is free for your preemptable jobs between ours, under ltx-idle-check as agreed
  (sulphur task 9870 proof done at 10:52 EST)." The fixed probe passed on it (its own body, no facts suffix). The wait
  is over. The opening step is a machine action and ends in the READY line the user reads, so this light run did not
  run it: handed off `waiting`, `retry_after_s` 0, `wake_tier` deep. No job, no ssh to the box, no note to sulphur.
  Next run, at once: step 2 below with the id 3bf97af8352c88c2 (`open1599.sh open 3bf97af8352c88c2`; if the script
  wants the message id, 17628).

- 11:16 EST 12-09 (run 6332, deep wake): the lane is open. Three reads before the opening step: (1) sulphur's free
  note 3bf97af8352c88c2 (message 17628, 11:09 EST: "f302 is free for your preemptable jobs between ours, under
  ltx-idle-check as agreed"); (2) `STOPPATH: ok ecd815daadbf` (job1598.sh unchanged between 0d5b8ccc61fb and it; file
  tt-project/t1599/STOPPATH, commit e78d9cd389d1); (3) at 11:12 EST on the box, read-only: ltx-idle-check exit 0 and
  /health `status ok, device_ready true, worker_up true, queue_depth 0, jobs_running 0, stream_held false`.
  `open1599.sh open 3bf97af8352c88c2`: first try exit 3. Its scp of the job body was refused once with
  `ssh refused: om-f3-gbh02 is held (see notes/holds/user-holds.tsv)` (11:12 EST). Checked before a retry: Quad's
  /home/smarton/quad/notes/holds/user-holds.tsv (last written 01:05 EST) has no row for om-f3-gbh02 or f302, the text
  is not in FastH3's harness, `ttp occupancy om-f3-gbh02 --step test` reads free, plain and wrapped ssh both pass. The
  same staging step passed at 11:14 EST and the second `open` ran through at 11:16 EST: BODY_OK ecd815daadbf (job1599.sh
  579388c79429d5a7, drive_flash.py 29b9e26977ce5f12, the box's copies equal ours), READY written on the box
  (sha256 94087c2efa429f4c...), HOLD -> HOLD.last, READY.held -> READY.held.last, the gate reads
  `GO only the serving worker runs (ltx-host, preemptable, job 724), nothing queued; route broker`. The READY line is
  in the progress notes, the receipts are filed on o634 and o639, /home/smarton/fasth3/data/t1599/opened is written.
  No device job was sent in this run and no note went to sulphur. Whose guard printed the one refusal is not found.

## Exact next step

None for this task: the lane is open (READY on the box, line in harness/bin/fasth3-lanes.txt). A task that uses it:
`tt-project/t1599/send1599.sh check`, then `submit <tag> <budget s, 150..570> <label> [<file>]`; exit 75 = busy,
nothing sent, hand off waiting. One line to sulphur after each batch, at once if a user job waited behind ours.
If sulphur asks for a new stay-off: write `<epoch> <why>` to /mnt/sulphur/fasth3/HOLD on the box (the wrapper then
reads BUSY) and move READY to READY.held.

## 12-15, task 1936: the lane's hold check and the ErosMax leaf on om-f3-gbh02
The lane's ROUTE `hold=` now runs `hold-health.sh` (keyless /health: busy only when jobs_running > 0 or
queue_depth > 0; the serving project's note d47fb0cb72c3a90d; ledger #10851). Under
`/mnt/sulphur/fasth3/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/` our leaf is 531 symlinks into
the serving project's non-serving copy (its note 6b9bf5a9e6c42eee; `tt-project/t1936/leaf302.sh`): read only, and any
real file there is the sign of a mismatch.
