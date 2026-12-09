# t1599: f302 (om-f3-gbh02, OM-F3-GBH02, TYO2 serving box) as a preemptable FastH3 lane

Order o634 (user msgs 4346, 4379, 4386). Users first on this box. Times are EST (America/Toronto).

## State (03:25 EST 12-09, run 6116)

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

## Exact next step

State at 03:45 EST 12-09 (run 6116): set-up whole (SETUP_OK 03:21:48 EST, `setup1599b.log`), cache leaves BUILT on the box
by job 702, proof clip still open, chain `chain1599` running detached.

- Copy of the Flash transformer leaf from blx04: DROPPED. The line blx04 -> f302 carries about 2.5 MB/s whatever the
  stream count (1 stream 2.2, 8 streams on the shared ssh connection 2.0, 8 on connections of their own 2.5 MB/s): 36 G = 4 h.
  The part copy on the box was removed. Never run `stage1599.sh cache` again (it would move a `.copy-*` into the built leaf).
- Job 702 (tag p1, 03:30:37-03:40:12 EST, note a1e3398d2905587f to sulphur before it): built the transformer leaf (500
  tensors, 38.5 G, written in 75.5 s; load 174.2 s), text encoder (452 tensors, 50.4 G, 36.7 s; load 114.7 s), VAE decoder
  (load 68.3 s), vision tower (9.8 s), VAE encoder t1_h256_w256 (14.2 s), audio decoder; model loaded in 409.3 s; JIT cache
  was cold (0/1321 hits; 2.0 G now in `cache/jit`). With 35 s left the driver began the warm clip; timeout(1) sent SIGTERM
  25 s past the deadline, the stop came inside a kernel build (log line 1760 `TT_THROW: ncrisc build failed`, the first
  error line; pytest still `1 passed in 558.92s`, the chips closed cleanly). job1599.sh classed rc 124 as FAILED and left
  exit 6 in the broker (`702 ubuntu 570.4s failed 6`). FIXED: rc 124 is now a stop on time, exit 0 (commit below);
  re-staged. Sulphur's worker was back 6 s later (job 703, 03:40:18 EST), 32 of 32 chips there.
  The hold check read `idle` at every read while our job held the chips: the users-first watch does not trip on our own job.
- Sulphur told of that end in note e5778c29ce403637 (`note-sulphur-5.txt`).
- Lane folder is 97 G now (cap 250 G): text encoder leaf 47 G, transformer leaf 36 G.

1. `chain1599.sh 2 4` runs detached (run folder 6116: `chain1599.log`, `chain1599.rc`): per tag it waits for
   `send1599.sh check` GO, submits one job, waits, reads RESULT; DONE -> `after` + `rows`; rc 0 DONE, 3 tags used up,
   5 no RESULT, 6 submit refused, 7 FAILED, 75 no window in 3 h. Wake when
   `ttp detach --check tt-project/state/runs/6116/chain1599.rc` passes; read `chain1599.log`.
2. rc 0: read `/home/smarton/fasth3/data/t1599/ROWS.txt` (ROW, RECONCILE, GAP, CMP, BYTES_EQUAL or BYTES_DIFFER),
   `ttp note --to sulphur` that the batch ended (job ids, RESULT, worker back), `send1599.sh ready`, add the line
   `om-f3-gbh02 om-f3-gbh02 /mnt/sulphur/fasth3` to `tt-project/harness/bin/fasth3-lanes.txt` (tp-commit),
   `ttp note "READY: f302 /mnt/sulphur/fasth3/READY <bytes equal or not>"`, `ttp obligation receipt o634 "<evidence>"`,
   `ttp obligation progress o639 "<evidence>"` (this task's part of o639 is the box, not the table).
3. rc 7 (FAILED): on the box the last 20 lines and the first error line of `jobs/<tag>/flash.log` before any cause is
   named; tell sulphur. rc 75 or 3: start the chain again with the next free tags (`chain1599.sh <n> <n+2>`), hand off waiting.
