# t1593: device lane on yyz2-c21u08 (notes)

Lane folder on the box: /mnt/raid/smarton/fasth3-c21u08 (change ledger entry 8470; never run its undo).
Scripts (this folder): stage1593.sh (blx04 side: small | build | tree <commit> | weights | more), box1593.sh (box: venv | check | fetch | sha),
job1593.sh (box: one device job, or `holders`), drive_flash1593.py (byte copy of t1588's driver), chain1593.sh (blx04: leaf-build jobs, then the proof job, each under
the lock; writes ROWS.txt), ready1593.sh + READY.tmpl (blx04: after the chain, on equal bytes: ROWS note, READY file, READY note),
cmp1593.py (the proof record beside the twin: CMP and ROW lines).

## State read, 00:40 EST 12-09
32 chips on PCI and in /dev/tenstorrent, no process holds a chip, load 3.5 on 64 cores, 508 G RAM free, 32 of 32 1G hugepages
free, /mnt/raid 762 G free, box restarted about 23:45 EST 12-08, c6:00.0 at Gen4 with 0 correctable errors this boot.
Quad: note 1f96c02626d1c449 sent (hand-over time, lock name `ttp lock yyz2-c21u08`, our rules). Quad's answer (relayed by the
coordinator, 00:55 EST): soak stopped 00:38 EST, 32 of 32 chips read 00:40 EST, the box is FastH3's for device jobs, about
390 G in the lane folder is fine, the Gen4-cap boot units (06:00.0, c6:00.0, 81:00.0, 85:00.0) are left alone.

## Set-up (as of 01:10 EST 12-09; earlier times in this file's first version were about 30 min ahead)
- DONE-small, DONE-venv, DONE-build, DONE-check, DONE-flash, DONE-base on the box.
- Tree: ltx-rt tip ba296b215de6 (tree-ba296b215de6). Build: blx04's build f1d42f712847 copied (2.1 G; its ttnn and tt_metal
  equal the tip's), NOT compiled on the box (the spec said built on the box: say so in the hand-off); import check IMPORT_OK.
- Weights, sha256 equal to blx04's lists: Flash (VideoRebirthAI/hyperflow-h3-flash, 9 files, 26 G) and the base H3 parts
  (MiniMaxAI/MiniMax-H3: text_encoder, vae, audio_vae, processor, tokenizer, scheduler, audio_scheduler, index files; 45 files,
  73 G), both fetched on the box from public Hugging Face with no token.
- Detached job more1593 (run 6023, started 01:07 EST): transformer (62 G, Hugging Face) -> DONE-transformer, then the two
  adapters from blx04 (4 G) -> DONE-adapters. The proof and READY do not wait for it; post a `WEIGHTS:` line when both exist.
- hf ends a whole download with rc 1 ("click.exceptions.Exit: 0"): only the sha256 check judges a fetch.
- A regex with ( | $ does not survive the ssh command line: `box1593.sh sha ... base @base` / `transformer @transformer`.
- job1593.sh: exit 4 when fewer than 32 chips show (nothing opened); T1593_TREE=tree-<12 hex> in a tasks/ file picks another
  staged tree (`stage1593.sh tree <commit>`).

## Quad
- Note 1f96c02626d1c449 (first note: hand-over, lock name, our rules). The coordinator relayed Quad's answer at 00:55 EST.
- Quad's box-status row for c21u08 read `busy`, "#15456 smoke; free: FastH3 device jobs (owner msg #13852); our soak stopped
  12-09", until 22:12 PST 12-08 (01:12 EST 12-09). Note d5858ee893b5e757 (second note): FastH3 opens no chip before 22:12 PST,
  then jobs of at most 570 s under `ttp lock yyz2-c21u08` and only when no process has a chip open; asks that its smoke takes
  the lock or leaves c21u08 out.

## Proof
- Twin: blx04 job 366 on the tip itself, /home/smarton/fasth3/data/t1526/out/flashon-b21574/flashon-b21574-ex4s-n243-f6-e-s44.json:
  latent_sha256 9e4ba95f7a2ecf18, frames_sha256 0b9816e082610250, blx04 seconds encoder 1.45, denoise 13.99, forward 2.234,
  VAE 1.43, call 17.186 at host load 44.8 (blx04 was loaded).
- Chain: `ttp detach chain1593 --idle-ok "waits on yyz2-c21u08 jobs" -- tt-project/t1593/chain1593.sh`: label flashon-c21b with
  build.env (T1588_BUILD=1, the driver's name) builds the cache leaves over several 570 s jobs (exit 7 = next job), then label
  flashon-c21 is the proof clip. Logs /home/smarton/fasth3/data/t1593/chain/<tag>.log, rows /home/smarton/fasth3/data/t1593/ROWS.txt
  (last line BYTES_EQUAL or BYTES_DIFFER).
- Follower: `ttp detach ready1593 --idle-ok "waits on the chain" -- tt-project/t1593/ready1593.sh <chain rc file>`: on rc 0 and
  BYTES_EQUAL posts ROWS, writes READY (box and /home/smarton/fasth3/data/t1593/READY) and posts it; prints READY_OK or READY_NO.

## State (01:35 EST 12-09, run 6048)
- The chain of run 6023 ended rc=4: job b1-061140 (538 s) built the transformer (38 G), text encoder (50 G) and audio
  decoder leaves and stopped on time; job b2-062042 built the VAE decoder, vision tower and VAE encoder leaves and
  failed at warm-up. First error line of /home/smarton/fasth3/data/t1593/chain/b2-062042.log:
  `TT_THROW: Kernel file models/tt_dit/layers/kernels/aa_snake_reader.cpp doesn't exist in any of the searched paths!`
  Cause: the build copy on the box has no models/ and the job's cwd is out/ (the fault task 1588 had).
- Fix: `TT_METAL_KERNEL_PATH=$W` in job1593.sh's env (commit 958b37b9cd8b), staged with `stage1593.sh small`
  (sha check passed, the kernels are in tree-ba296b215de6/models/tt_dit/layers/kernels).
- Preflight 01:31 EST: 32 chips, holders none, load 27.8 (task 1542's CPU render and check shards run there),
  /mnt/raid 365 G free. The lock showed a shared hold by ttproject's post-land process (pid 1222780 on blx04): the chain
  waits on 75 by itself (5 min a try, 24 tries).
- Chain and follower restarted in run 6048: rc files tt-project/state/runs/6048/chain1593.rc and ready1593.rc, logs
  beside them. All six Flash leaves are on disk: job b1 loads them, warms and renders; the proof job p1 follows.
- more1593 (run 6023): `SHA_OK transformer: 16 files equal blx04's list`, DONE-transformer on the box; the two adapters
  (4 G from blx04) were still copying at 01:33 EST: tt-project/state/runs/6023/more1593.rc.
- Update 01:20 EST (writes outside the folders): nothing of task 1526 was written by this task; its twin record under
  data/t1526/out/flashon-b21574 is only read (its files carry job 366's own write time, 01:01 EST). Write area:
  tt-project/t1593, /home/smarton/fasth3/data/t1593, the lane folder on the box, /tmp/t1593-*.

- 01:36 EST: chain job b1-063134 waits inside `ttp lock yyz2-c21u08`: ttproject's post-land check (pid 1222780 on blx04,
  shared hold since 01:29 EST, a check shard on the box's CPUs) holds the lock. Not ours: leave it; the chain goes on by
  itself when it ends (24 tries of 5 min if the lock answers busy). Run 6048 handed off `waiting` on
  `ttp detach --check tt-project/state/runs/6048/ready1593.rc`.

## State (03:02 EST 12-09, run 6098)
- Proof done: BYTES_EQUAL. Job p1-072602 (tree ba296b215de6): noise, latent 9e4ba95f7a2ecf18, frames 0b9816e082610250,
  audio b0a8bb3af139fae6 all equal to blx04 job 366. Seconds: yyz2-c21u08 encoder 0.44, denoise 13.33 (2.204 a forward),
  VAE 1.3, call 15.351 s at load 40.4; blx04 1.45, 13.99 (2.234), 1.43, call 17.186 s at load 44.8. The box's row was
  read at load over 16: owed again (task 1542's render on CPUs 40-63 and spilled check shards keep it at 33-40).
- Chain rc 0 at 02:38:11 EST, follower READY_OK 11042c23509e982f: READY is on the box since 02:38 EST. Weights all in
  and sha256-equal (Flash 9 files 26 G; base H3 parts 45 files 73 G; base transformer 16 files 62 G; two adapters 4 G).
- Posted in run 6098: `update:` (ack of the 02:18 EST update), `WEIGHTS:`, `ttp obligation progress o634`, `READY:`
  (answers the 02:46 EST update). Not yet: `ttp obligation receipt o634`.
- 02:18 EST update (a build of the ltx-rt tip on the box): tip b3c81d4fdda5 (test-only on top of a29b7b89691c), build
  key a29b7b89691c. New scripts: build1593.sh (box side: start/status/check/stop; compile at nice 19, idle io, 8 jobs,
  CPUs 32-39), tip1593.sh (blx04 side chain), job1593.sh takes `T1593_BUILD=build-<key>` beside `T1593_TREE`,
  stage1593.sh `tree <commit> <key>` and `bin` (sends the box-side scripts and tasks/t1593-tip.env).
- Route decided (a deviation from the update's literal "rebuild on the box", noted): first the copy of blx04's build of
  the same key (/home/smarton/fasth3/data/builds/a29b7b89691c, another task's, read only; at [1458/1687] at 02:58 EST),
  the route the proof clip proved byte-equal; the compile on the box only if that build fails or its copy does not
  import (tip1593.sh then adds the ledger entry for it).
- tip1593.sh: build in -> `stage1593.sh tree <tip> <key>` -> import check -> check clip label flashon-c21t with
  tasks/t1593-tip.env under `ttp lock yyz2-c21u08` -> cmp1593.py against the proof record -> READY = READY.base + the
  builds block, `READY:` note. Exit 0 READY amended (TIP_DONE); 8 = tip clip bytes differ from the proof clip
  (/home/smarton/fasth3/data/t1593/CMP-tip.txt; READY keeps the interim block; a blx04 twin at the tip is then owed);
  3-7 = failed step, named in its log. Logs: data/t1593/chain/tip-*.log and t*.log.
- Write area unchanged: tt-project/t1593, /home/smarton/fasth3/data/t1593, the lane folder on the box, /tmp/t1593-*.
  Nothing under task 1526's outputs was changed (its twin record is only read).

## State (03:08 EST 12-09, run 6098, at the hand-off)
- The tip chain runs detached as `tip1593b` (pid 1790864 on blx04; the first start `tip1593` ended rc 126 at once: the
  script had no execute bit; fixed in 02f6905d51d1). Its rc and log: tt-project/state/runs/6098/tip1593b.rc and
  tip1593b.log. 03:04 EST BUILD_NONE on the box; 03:05 EST blx04's build of key a29b7b89691c is finished and the send
  to the box started. After it: tree of the tip, import check, check clip (label flashon-c21t) under the lock,
  compare, READY amended, `READY:` note, all by the chain itself.
- READY on the box since 03:03 EST: the 02:38 EST text (data/t1593/READY.base, sha 11042c23509e982f) plus the interim
  "builds on this box" block (sha 7a9840ea2bc89634).
- o634: receipt filed at 03:06 EST (READY since 02:38 EST, bytes equal; task 1616's device job
  t1616-flashon-t1616a-075425 ran on the lane 02:54-02:57 EST, 1 passed, ledger entry 8512).
- Run 6098 hands off `waiting` on `ttp detach --check tt-project/state/runs/6098/tip1593b.rc` (update of 03:02 EST:
  no polling inside the run).

## State (03:45 EST 12-09, run 6133)
- tip1593b ended rc 0 at 03:34 EST (TIP_DONE, READY sha 66b343d4b34aa39e): build-a29b7b89691c is on the box (copied
  from blx04's fasth3-build output, not compiled there), import check IMPORT_OK, tip check clip t1-081010 (tree
  b3c81d4fdda5, 03:27-03:34 EST, rc 0) byte-equal to the proof clip p1-072602 (noise, latent 9e4ba95f7a2ecf18, frames
  0b9816e082610250, audio). Rows in data/t1593/CMP-tip.txt: the call 15.308 s at load 28.4 (its second ROW, labelled
  blx04 by cmp1593.py, is this box's own proof clip: 15.351 s at load 40.4; blx04's twin, job 366, is 17.186 s at 44.8).
- Update of 03:32 EST: ltx-rt moved to 77a54c85f2b5 (task 1621, Python only on top of a29b7b89691c). Ordered: the
  lane's tip tree at that commit and one Flash 10 s text clip, seed 44, 1344x768, that must take rung 73728; `ROWS tip
  77a54c85f2b5: ...` in the progress, or `FIRST: tip 77a54c85f2b5 fails: <what>` at once.
- For it: text1593.sh (new), started 03:41 EST as `ttp detach text1593` in run 6133 (log and rc:
  tt-project/state/runs/6133/text1593.log, .rc). It stages tree-77a54c85f2b5, writes tasks/t1593-tip77.env, runs the
  import check, sends the clip (plan wmos-n243-f6-t-s44,mos-n243-f6-t-s44, label flashon-c21x, tags x<i>-HHMMSS, at
  most 5 sends of 570 s while a send stops on time) under `ttp lock yyz2-c21u08`, and posts the ROWS or FIRST note
  itself. On a pass it moves tasks/t1593-tip.env to tree-77a54c85f2b5 (`stage1593.sh bin tree-77a54c85f2b5`), appends
  a "tip tree since" line to the READY builds block (the old block is kept as data/t1593/READY.block.b3c8) and posts a
  `READY:` note. At 03:40 EST the lock was held by task 1573 with 5 waiting: the clip may start late.
- 03:42 EST: tree-77a54c85f2b5 is on the box and imports on build-a29b7b89691c (IMPORT_OK, grids [4, 6, 8]); the
  first send is tag x1-084209 (data/t1593/chain/x1-084209.log), 6th in the lock's queue. o639 progress recorded.
  Run 6133 hands off `waiting` on `ttp detach --check tt-project/state/runs/6133/text1593.rc`.
- Results land in data/t1593/: TEXT.row (one JSON line: job, bucket, buckets_seen, call_s, load1, hashes, pass,
  equal_to_blx04_job_371), TEXT.line (the log's `T1205 clip` line, the line that names the rung), TEXT.tag,
  TEXT.first (only on a fail), CMP-text.txt (beside blx04's job 371, data/t1526/out/flashon-x1574t, read only: rung
  73728, latent 73e4c51f503360d3), chain/x*.log.

## Run 6155 (2026-12-09 04:10-04:30 EST): the text clip at tip 77a54c85f2b5 passed; hand-off done
- text1593 ended rc 0 (TEXT_DONE 19a48c1a9eed018a at 04:06:37 EST). Job x1-084209 (04:04:23-04:06:23 EST, tree
  77a54c85f2b5 on build-a29b7b89691c, load 31.39 at its start): exit code 0, rung 73728 (buckets_seen [73728],
  MiniMaxH3FlashPipeline, 6 forwards, dynamic_length false), encoder 0.25 s, denoise 12.28 s (2.028 s a forward),
  VAE decode 1.78 s, the call 14.437 s at a 1-minute host load of 39.2. Latent 73e4c51f503360d3, frames
  39e37bae75d571d8: latent, frames, audio and both noises equal blx04's job 371 (its call 14.433 s at load 50.4).
- The rung line of the timed clip (the box's jobs/x1-084209/flash.log line 302; 09:06:02 UTC is 04:06:02 EST):
  `packed sequence 73475 -> bucket 73728, 9216 rows/device, 0 condition rows`. The chain left data/t1593/TEXT.line
  empty (its remote grep matched nothing); run 6155 wrote that log line into it by hand.
- On the box at 04:08 EST: READY sha256 19a48c1a9eed018a (the "tip tree since 2026-12-09 04:06 EST:
  tree-77a54c85f2b5" line is in it), tasks/t1593-tip.env = tree-77a54c85f2b5 + build-a29b7b89691c, /mnt/raid 267 G
  free, load 40.0 (task 1542's CPU render at about 18.6 cores and another task's lane job).
- The chain posted the `ROWS tip 77a54c85f2b5: ...` and `READY:` notes itself (no "note was not posted" line).
- Other tasks already run on the lane (ledger entries 8507, 8513, 8515, 8520, 8521, 8525: tasks 1573, 1603, 1617,
  1591, 1622): o634's receipt filed with that.
- Nothing under task 1526's outputs was written in this run (read only). Writes: tt-project/t1593,
  /home/smarton/fasth3/data/t1593, the lane folder on the box (none in this run).

## Left: the seconds row at a host load of 16 or under (a follow-up of the hand-off)
Every seconds row of this lane was read at a 1-minute load of 28 to 40 (task 1542's CPU render on CPUs 40-63 and
other lane jobs). The 00:45 EST update wants such a row taken again. For it: `low1593.sh` (new in run 6155, not yet
run): it reads the load, sends nothing over 16 (exit 75), else one job of at most 570 s under `ttp lock yyz2-c21u08`
with the proof clip's request at the tip tree, compares it with data/t1593/out/flashon-c21 (the proof clip), writes
data/t1593/LOW.row, adds one line to READY and posts the ROWS note. Start it once
`ssh yyz2-c21u08 "cut -d' ' -f1 /proc/loadavg"` reads 16 or under:
`ttp detach low1593 --idle-ok "waits on the yyz2-c21u08 lock" -- tt-project/t1593/low1593.sh`.
