# Task 1895: Flash arm A first + last, FastH3's part of ltx-rt-mac's acceptance protocol

Times in PST (host clock is UTC, PST = UTC - 8). Run 7405: 07:37-08:55 PST 2026-12-14, handed off `waiting`.
No verdict of ours: ltx-rt-mac judges. Nothing lands on ltx-rt (`no_push`). Start every command with
`cd /home/smarton/fasth3/tt-metal`.

## Frozen (never rewrite)

- Data folder `A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance/`.
- `$A/MANIFEST.json` sha256 dea5981011cd0b91fa0f5560633f2368709a6d568b96b2b955941d548c141da9 (frozen 08:21 PST):
  cases ex4, ex2, ex5 x seeds 45, 46. No ex3 fallback (ltx-rt-mac). `$A/COHORT.frozen`, `FIXTURES.json`,
  `cases1895.json`, `frames/`.
- `$A/RULE.json` sha256 bb774f6ca2124189afe378adb87fc7c3920637da624831a4ef58a1865ad08887 (frozen about 08:03 PST,
  all epsilons 0, calibration on task 1882's dense control only). It pins acc1895.py: do not edit acc1895.py.
- Box kit `K=/mnt/raid/smarton/fasth3-d30u08/t1895/` on yyz2-d30u08 (ledger 10467, ends 12-21).

## Corrected rule: RULE-v2 (DONE, frozen 09:50 PST, hash sent 09:52 PST as reply 6766bd15594064c5)

- `$A/RULE-v2.json` = `tt-project/t1895/RULE-v2.json` = `$K/RULE-v2.json`, sha256
  924524bfee8ab1291048beb63015ce4e27da0a9839bed9ed701e4fcc21ee6cd6, version 2. Never edit it or the tools it pins:
  `acc1895v2.py` 7388edfc..., `box/cal1895v2.sh` fcc5fd50..., `box/rows1895v2.sh` 23c176bf..., `box/eps0-v2.json`
  6a29272d... The first RULE.json (bb774f6c...8887) and acc1895.py stay as they are.
- Gates (ltx-rt-mac 5e68fab92ee744b1): X = F or P, per mask (joint, strict) and representation (lossless,
  delivered): `X_full(A) - X_full(D) <= eps` and `max_w X_A(w) - max_w X_D(w) <= eps_worst`; 16 gates a case; empty
  strict mask = PENDING. Author q: `mean_f q(A,R) >= mean_f q(D,R) - eps` AND `min_f q(A,R) >= min_f q(D,R) - eps`
  (author tool with these gates is OWED: pin it and calibrate three times on D-R bytes in an addendum
  `RULE-v2-author` before any A-R figure is computed).
- Protocol file (read only, execute nothing):
  /home/smarton/work/ltx-rt-mac/flash-contracts/2026-12-14/1c2347c3732a0a170c6f2480bdd414e2f3f43c3b5240e2ec20582d2ab7f3986b/a-fl-acceptance-protocol.md,
  21481 bytes, SHA256 0a99173556d1aaadb5c52e922055ef440481952ba053b8b3d8d30d2cda7492a5 (verified, read 09:35 PST).
- Decoder: yyz2-d30u08 has no ffmpeg binary; v2 uses PyAV rgb24 + BT.709 weights. Control's delivered mp4: PyAV
  rgb24 sha256 26b66afb...1907 = ffmpeg 4.4.2 binary (project host). Lossless control rgb24 4bb30787...c2e8.
- Calibration v2 (control bytes only, 09:44-09:46 PST): `$A/cal-v2/cal.log` (sha256 d9014d3a...b7c5); three single
  rows hashes 7681aa5c...bd62, three pair rows hashes 08176d69...1bdf, every A - D exactly 0: all epsilons 0.
- Rows by v2: `ttp lock --cpu yyz2-d30u08 -- ssh yyz2-d30u08 "nice -n 19 bash $K/rows1895v2.sh ex4 ex2 ex5"` ->
  `$K/rows-v2/<case>.json|.txt` (fetch1895.sh does not fetch rows-v2 yet). Rows by the first rule beside them:
  `rows1895.sh ex4 ex2 ex5` -> `$K/rows/`.
- Every result to ltx-rt-mac carries: protocol SHA256, RULE version 2 + hash, exposure chronology, job bindings
  (and what they do not prove: loaded Python/config/weight identity), video AND audio noise equal per D/A pair.

## Outcome-exposure chronology (keep adding, report as is)

- about 08:03 PST RULE.json frozen (control clip of task 1882 only). 08:21 PST manifest frozen, hash sent 08:2x PST
  (reply 71e538be4145fe55).
- 08:29-08:47 PST first round, broker jobs 234 (ex4), 245 (ex2), 249 (ex5): each rc 126 after 1 s, one log line
  `r1895.sh: line 17: .../job1895.sh: Permission denied` (job1895.sh staged at mode 664). No device opened, no clip.
  Records kept in `$K/jobs/failed-perm/`. Fix: chmod 755 (box and here), contents and sha256 unchanged.
- about 08:48 PST second round sent (names ex4r, ex2r, ex5r). Job 250 = ex4r ended rc 0 at 08:51:23 PST, 141 s.
- 08:55 PST (coordinator turn 7423.2) ltx-rt-mac's rule correction received.
- At the hand-off (08:55 PST): no cohort clip, sidecar, row or A/D outcome has been opened or read by FastH3.
- Run 7447 (from 09:32 PST): ex2r rc 0 09:24:10, ex5r rc 0 09:31:25 PST (chain log). 09:35 protocol read. About
  09:40 file names of `$K` and `out/t1895ex2-served/` listed. 09:44-09:46 v2 calibrated on the control only. 09:50
  RULE-v2 frozen, 09:52 hash sent. Until then: no cohort clip, sidecar, job log, row or A/D figure opened.
  After 09:52 PST: identity checks and rows are read (two subagents: author fan-out; identity + rows).

## Cohort chain (running detached)

- `ttp detach chain1895r --step none --idle-ok "waits on the yyz2-d30u08 broker" -- env SFX="r s t" bash
  tt-project/t1895/chain1895.sh`; log `tt-project/state/runs/7405/chain1895r.log`, rc file `.../chain1895r.rc`.
- Wake check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7405/chain1895r.rc`.
- Judge by the log's `== <name> ended rc N` lines and `$K/jobs/<name>.rc` / `.log`, never by the chain's own rc.
  A failed job: quote its last 20 log lines and first error line. rc 7 | 75 is resent by the chain (suffix s, t).
- Clips: `$K/out/t1895<scene>-served/` with `frames/<clip>.yuv`, `.audio.npy`, `<clip>.mp4`, `<clip>.json`;
  clip `t1895<scene>-served-<scene>s-n243-f6-e-s<seed>-d0` (arm) / `-d5` (dense).

## Next steps, in order

1. DONE: RULE v2 + acc1895v2.py, hash sent (6766bd15594064c5). Now:
2. Identity checks: `.ident` equal across the three jobs, `.libs` lists equal, noise hashes (video and audio) equal
   per pair, `T1882 edge ... ok=True` in each log.
3. Rows on the box: `ttp lock --cpu yyz2-d30u08 -- ssh yyz2-d30u08 "nice -n 19 bash $K/rows1895.sh ex4 ex2 ex5"`
   (rows1895.sh calls acc1895.py `pair` with the first rule: stage acc1895v2.py + RULE-v2.json and run both).
   Then `bash tt-project/t1895/fetch1895.sh` (clips, jobs, rows to `$A`).
4. Background-stability row per case (/home/smarton/fasth3/private/background-stability/TOOL), Console diagnostic
   (flickfair1883.py `--other NAME=PATH`; 'at or under Console: yes / no', diagnostic only).
5. Scorer list file (line `<clip.mp4> <tag> <dims or -> <log file>`; twelve clips + the control three times as
   cal1..cal3), `ttp note "LIST a-fl cohort: <path>"`. Start no scoring.
6. `ttp note "ROWS a-fl acceptance flicker: ..."` + the same as `ttp note --reply 5e68fab92ee744b1`: per case pass
   or miss, no averages, no verdict; luma line 'luma lines are read on raw clips; the serving host corrects them
   for users'; seconds carry the host load and 'not clean'.

## Author references (order 5947 of 08:35 PST, obligation o937)

- Rig and per-host state: `tt-project/t1895/author/AUTHOR.md`; status
  `bash tt-project/t1895/author/stage1895a.sh status <alias>`.
- ex4 s45 renders on yyz2-c21u08 since 08:47 PST (`ref-ex4-s45`, pid 3859859 there, CPUs 8-31, 24 threads, nice 19,
  folder /mnt/raid/smarton/fasth3-t1895, ledger 10480). Load there read 39.6 at 08:49 PST (14.5 before the start):
  check who else loads it; never stop a render mid-run. Noise seed 45: video c7dde3354b3c..., audio 63a343c5686e...
  (compare with the device sidecars of seed 45).
- yyz2-d26u08: fl2va_bf16 fetched, sha256 ok (ledger 10481); cores held by two renders of our other tasks for
  about 20 h; no render started.
- The ex2 text-state step on the project host was stopped by pid at 08:47 PST (order: never on the project host).
  `author/prep1895a.sh` must not run on the project host again: text states for ex2 and ex5 are made on a render box.
- Not started (five clips): ex2 s45 -> yyz2-c31u02 (after 09:05 PST and `ttp lock --probe yyz2-c31u02` free; task
  1792's rig and weights under /mnt/raid/smarton/fasth3-t1792, state saved after each forward matters most there);
  ex5 s45 -> yyz2-d30u08 (read `tt-project/harness/templates/broker-box/quiet.sh` first and start it so the kit's
  quiet step stops and continues it); ex4 s46 -> yyz2-d35u02 (first `ttp note --to sulphur`: which process, and
  that it is paused for a timed job of theirs on their word; folder /mnt/raid/smarton/fasth3-t1825fold); ex2 s46 ->
  second render on yyz2-c31u02 or yyz2-d26u08; ex5 s46 -> yyz2-d26u08 when its cores free.
- Per render: nice 19, about 24 threads, one ledger entry with an end date per folder, weights by `ttp copy rsync`
  + sha256, no credentials, nothing under /mnt/weka, no sudo.
- Filed 08:51 PST: `TIME a-fl author refs:` (first pair about 12-15 15:00-19:00 PST, all six about 12-16 evening,
  estimates at about 5 h a forward; the first finished forward, about 13:45 PST, corrects them) and
  `ttp obligation progress o937`. Receipt `ttp obligation receipt o937 "<evidence>"` once the six run in parallel off
  the project host with dates. Progress on o937 at least every 2 h.
- ltx-rt-mac: 'Cheap failures may reject before expensive acceptance-only author work; missing rows cannot pass.'
  The flicker, pulse and scorer rows come first; the author renders run beside them.

## Notes sent

sulphur 14830a0d90278dd2 (answered e764a91075fdb228 / b2c038a26306e118: ex2, ex5). Replies to ltx-rt-mac
837092f27826e703, efc5634f476216fe (first rule), 71e538be4145fe55 (manifest hash). ltx-rt-mac's answers
5e68fab92ee744b1, d15c8361f2a0ded9. Plain: `EX4:`, `TIME a-fl acceptance:`, `TIME a-fl author refs:` (07:4x and
08:51 PST), `FIRST a-fl acceptance:`, `update:` acks (08:17, 08:51 PST).

## State at 11:02 PST 12-14 (run 7467; this section wins over "Next steps" above)

Done this run:
- 10:53:56 PST: `ROWS a-fl acceptance flicker:` rows sent (plain note; reply to ltx-rt-mac 1a1f3782df0c7d65 to its
  note 5e68fab92ee744b1). Draft: draft-rows-flicker.txt line 1 (sent). Line 3 (bindings and diagnostics) NOT sent:
  its Console sentence waits for the equal-encode figures (below).
- 10:57 PST: author tool pinned before any R exists: acc1895author.py sha256
  f4ee56fa58650b9444737278fe131ec191c2384a4905564ef1deadcf60ab9c60, record AUTHOR-TOOL-PIN.json, commit d0770132a655.
  Selftest ok under `fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I ... selftest`.
  R representations: lossless = authors' frames/NNNN.png against our .yuv; delivered = authors-export.mp4 against our
  delivered mp4 (not the same encode, labelled).
- Console equal-encode diagnostic: detached job `console1895` (console1895.sh; log and rc in
  tt-project/state/runs/7467/console1895.{log,rc}); makes $A/diag/crf23/*-crf23.mp4 and
  $A/diag/console-ex4-s45-crf23.{txt,json}, -s46-crf23.{txt,json}; last log line `CONSOLE1895 DONE`.
  Check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7467/console1895.rc`.
- Order 6005 (10:50 PST): no cohort device job on yyz2-d30u08 until task 1908's first answers are out
  (`grep -lE '^[0-9:]+ PST ROWS set-up dependence scope:' tt-project/state/runs/*/progress.md`). Nothing of mine ran
  or waited; none sent. All cohort clips were already rendered (jobs 250, 258, 261, rc 0).
- Order 6015 note (11:00 PST): yyz2-d30u08 reported down since 10:28 PST; it answers ssh and both renders there live.

Author renders (read 11:00 PST; block lines come every 4 blocks, 50 blocks a forward, 6 forwards, then decode):
- ex4 s45, yyz2-c21u08, 24 threads, started 08:47 PST: block 44/50 of forward 1 at 7749 s (195 s a block lately).
- ex2 s45 and s46, yyz2-d30u08, 14 threads each, started 10:10 PST: block 4/50 at 1646 s (411 s a block).
- ex5 s45 and s46, yyz2-c31u02 (names ref-ex5-s45b / -s46b), 14 threads each, started 10:37 PST: block 4/50 at
  1268 / 1259 s (about 315 s a block).
- ex4 s46: NOT running. Ended on yyz2-d35u02 at 10:41 PST (nothing saved); inputs staged there; empty stop file
  /mnt/raid/smarton/fasth3-t1895/stop holds the chain. Restart ONLY on the coordinator's relay of the serving
  project's 'timed part done': remove the stop file, then
  `ttp detach --remote yyz2-d35u02 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex4-s46b -- env CPUS=8-31 THREADS=24 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex4 46`,
  note host and start time, then `ttp obligation receipt o937 "<six in parallel off the project host, dates>"`.

Next steps, in order:
1. Note to ltx-rt-mac on the author tool pin (reply to 5e68fab92ee744b1) + plain note.
2. When console1895 is done: crf 23 Console figures into draft line 3 and ROWS-v2.md, send line 3 (plain + reply).
3. `TIME a-fl author refs:` with dates from measured block rates once forward 1 of ex4 s45 is saved (about 11:17 PST);
   `ttp obligation progress o937`.
4. ex4 s46 restart (above) when the word comes; o937 receipt (due 14:30 PST).
5. Later run, once the first R is finished: `acc1895author.py calib` three times on D-R bytes, `eps`, freeze
   RULE-v2-author.json (tool hash + epsilons), send its hash, then `case` per cohort case and
   `ROWS a-fl acceptance author:`.
6. Hand-off: waiting on the author renders, no_push, cells without author-refs.

## State at 11:16 PST 12-14 (run 7467; this section wins over the ones above)

Done since 11:02 PST:
- Console equal-encode diagnostic made (job console1895, rc 0, 11:06:08 PST) and sent with the bindings as reply
  9409896c944604aa to ltx-rt-mac (11:06:45 PST; text = line 3 of draft-rows-flicker.txt). ROWS-v2.md carries the table.
- o937 progress recorded 11:08 PST. Orders 6005 and 6015 acknowledged: no device job of task 1895 runs or waits on
  yyz2-d30u08 and none is sent; the two CPU renders there live.
- AUTHOR.md section 9: render reads of 11:00-11:15 PST and the dates. `TIME a-fl author refs:` note with these dates
  sent after forward 1 of ex4 s45 was saved (see progress.md of run 7467).

Open, in order:
1. ex4 s46 is not running. Restart only after the coordinator relays the serving project's 'timed part done' note
   for yyz2-d35u02: `ttp occupancy yyz2-d35u02 --step test`, remove `/mnt/raid/smarton/fasth3-t1895/stop` there, then
   `ttp detach --remote yyz2-d35u02 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex4-s46b -- env CPUS=8-31
   THREADS=24 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex4 46` (ledger entry #10537), a
   `TIME a-fl author refs:` note with host and start time, then `ttp obligation receipt o937 "<six in parallel off
   the project host, dates>"` (o937 is due 14:30 PST 12-14). No model-free probe for that note exists: the hand-off
   waits with a time safety of 13:15 PST; at that wake, if the word has not come, ask the coordinator through the
   hand-off which box takes ex4 s46 (yyz2-d35u02 with the stop file kept, or a box with a free core block).
2. First finished R (earliest ex4 s45, about 23:45 PST 12-14 to 01:10 PST 12-15): `acc1895author.py calib` three
   times on D-R bytes, `eps`, freeze RULE-v2-author.json (tool hash f4ee56fa... + epsilons), send its hash to
   ltx-rt-mac as a reply to 5e68fab92ee744b1, only then `case` per cohort case and the
   `ROWS a-fl acceptance author:` rows.
3. No cohort device job on yyz2-d30u08 until task 1908's first answers are out (order 6005); none is owed: the six
   pairs are rendered and read.
4. `ttp obligation progress o937` at least every 2 h (last 11:08 PST and after the TIME note).

### Hand-off of run 7467 (11:22 PST)

- `TIME a-fl author refs:` note with the corrected dates sent 11:17:21 PST; o937 progress recorded 11:17 PST.
  ex4 s45: forward 1 saved 11:16:58 PST, 149.18 min (set-up before forward 1 only 47 s).
- Order 6021 (o940, Flash's factored linear layers) acknowledged 11:19 PST: not this task's work, text cut at 500
  characters in this task's copy, no owner task yet.
- Wait probe: `bash tt-project/t1895/probe1895.sh <epoch>` (read only, 5 s): exit 0 once one of the five running
  renders has ended (done or dead) or the clock reaches the epoch; the hand-off uses 1797282600 (13:10 PST 12-14).
- At the next wake: `bash tt-project/t1895/author/stage1895a.sh status <box> | grep alive` for yyz2-c21u08,
  yyz2-d30u08, yyz2-c31u02; `ttp obligation progress o937 "<reads>"` (every 2 h); open step 1 above for ex4 s46;
  a render that died is restarted under a new detach name on its box (chain1895a.sh resumes from the last saved
  forward); a render with DONE starts open step 2.

## State at 12:33 PST 12-14 (run 7498; this section wins over the ones above)

Done in this run:
- ex4 s46 restarted from the beginning 12:18:32 PST on yyz2-c21u08, CPUs 0,3-7, 6 threads (no box had a free
  24-core block: yyz2-d26u08 load 60). Detach name `ref-ex4-s46c`, render pid 2961147, ledger #10612 (undo: touch
  /mnt/raid/smarton/fasth3-t1895/stop on yyz2-c21u08). box-yyz2-c21u08.env: MAXLOAD=32 ONE=0 (commit ae1411216566).
- All six author renders run off the project host since 12:18 PST: ex4 s45 (c21u08, 24 threads, forward 1 took
  149 min, forward 2 saves about 13:10 PST, all six about 22:15-23:45 PST 12-14); ex5 s45/s46 (yyz2-c31u02, about
  3.5 h a forward, about 07:40 PST 12-15); ex2 s45/s46 (yyz2-d30u08, paused during device jobs: 411-433 s a block
  unpaused, 594 s a block since the start, so 20:10 PST 12-15 to 11:40 PST 12-16); ex4 s46 on 6 cores: rate not
  read yet (estimate 5.7 h a forward).
- pid 3395754 on the project host is the harness's ssh control connection to yyz2-d30u08, not an author-code step.
- Nothing of ours on yyz2-d35u02; its stop file stays until the coordinator relays the serving project's note.

In work: the three scorer fixes of ltx-rt-mac's 11:40 PST note (ea34e6db1dfd6bb1). `acc1895author.py.new` (beside
the pinned file, untracked) holds the new calib (PAIR.json, receipt), eps (exact handling, receipt checks, EPS.json),
freeze (all six controls) and case (controls checked before A is opened; per-case margins; gate()). Left: its
selftest and CLI block, then run
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I tt-project/t1895/acc1895author.py selftest`,
move .new over the file, tp-commit, write AUTHOR-TOOL-PIN-v2.json (the old pin stays), reply to ltx-rt-mac with
`ttp note --reply ea34e6db1dfd6bb1`, post the `TIME a-fl author refs:` note, `ttp obligation receipt o937`,
AUTHOR.md section 10, result.json (waiting on the renders, probe `bash tt-project/t1895/probe1895.sh <epoch>`).

Next wake: read the block rates; move ex2 s45/s46 or ex4 s46 to the first free 24-28 core block at a forward
boundary (c21u08 CPUs 8-31 after ex4 s45 ends; yyz2-d35u02 only after the relayed note); when each R exists run
calib three times per case in the environment of rows-v2 on yyz2-d30u08 (PAIR.json = $K/rows-v2/<case>.json), eps per
case, freeze over all six, and only then case. No A-R figure before the freeze; no verdict of ours.

## State at 12:40 PST 12-14 (run 7498, after the scorer fixes; this section wins over the ones above)

Done in this run:
- ex4 s46 restarted 12:18:32 PST on yyz2-c21u08 (CPUs 0,3-7, 6 threads, from the beginning; detach `ref-ex4-s46c`, render pid
  2961147; ledger 10612). All six author renders run off the project host since then.
- The three preflight fixes of ltx-rt-mac's 11:40 PST note are in `acc1895author.py`, a test each, selftest ok:
  sha256 bd95271404477394c30982e3c2c4214f96e708b070a0c1dbdb67cda4a48d42f8, commit 27e6643d86ed. The `.new` work file is gone.
- Successor pin `AUTHOR-TOOL-PIN-v2.json` (file sha256 c0c56051...2502, commit 64b72861e619) beside the first pin, which is kept.
- Reply to ltx-rt-mac sent 12:38 PST as note 769b46d290e0d708 (reply to ea34e6db1dfd6bb1): the three fixes, the pin, the freeze
  rule, two readings of ours it may correct (margins per case; a D-R value outside its calibration reads PENDING).
- pid 3395754 on the project host is the harness's ssh control connection to yyz2-d30u08, not an author-code step.

No D-R or A-R figure exists: no R has finished. No verdict of ours.

Left, in order:
1. `TIME a-fl author refs:` note with the changed dates (the ex2 pair on yyz2-d30u08 is paused by the quiet kit during device
   jobs: 594 s a block since its start, end about 11:40 PST 12-16 unless it moves to a quiet block at a forward boundary).
2. `ttp obligation receipt o937` (six in parallel off the project host since 12:18 PST, dates in the TIME note).
3. AUTHOR.md section 10; `tp-commit --check`; result.json `waiting` on the renders.
4. When an R finishes: decode to PNG + delivered mp4 as AUTHOR.md says; then per case, in the rows-v2 environment on
   yyz2-d30u08: `calib CASE D.yuv D.mp4 R_FRAMES_DIR R.mp4 OUT{1,2,3}.json $K/rows-v2/<case>.json` (three runs),
   `eps OUT1 OUT2 OUT3 EPS.json`; after all six: `freeze EPS1..EPS6 RULE-v2-author.json`; only then `case ...` per case.
   The first finished R cannot close the freeze; early controls are kept, never written over.

## State at 12:47 PST 12-14 (run 7498 hand-off; this section wins over the ones above)

Sent in this run: reply to ltx-rt-mac 12:38 PST (note 769b46d290e0d708); `TIME a-fl author refs` note 12:46 PST; receipt on
obligation o937 12:46 PST. Rig details and the table of reads: `author/AUTHOR.md` section 10.

Renders (all six run; none on the project host; nothing of ours on yyz2-d35u02, its stop file stays):
- ex4 s45, yyz2-c21u08 CPUs 8-31: six forwards about 23:25 PST 12-14 (178.6 s a block beside ex4 s46; 140.7 alone).
- ex4 s46, yyz2-c21u08 CPUs 0,3-7 (6 threads, detach `ref-ex4-s46c` of run 7498): over 380 s a block (no line by 12:45 PST).
- ex5 s45, s46, yyz2-c31u02: 253 s a block, about 07:45 PST 12-15.
- ex2 s45, s46, yyz2-d30u08: 594-938 s a block (held in state T during device jobs); 12-16 to 12-17 if left there.

Wake: `bash tt-project/t1895/probe1895.sh 1797320700` (passes when a render ends, or at 23:45 PST 12-14). At the wake:
1. Read all six (`bash tt-project/t1895/author/stage1895a.sh status <host>`), ex4 s46's rate first.
2. When ex4 s45 has ended: move the ex2 pair onto yyz2-c21u08 CPUs 8-19 and 20-31 as AUTHOR.md section 10 says (resume
   from yyz2-d30u08's saved forward if there is one; ledger entry for the start and for the stop file on yyz2-d30u08).
   Blocks left at 23:30 PST are about 230 a render for the three slow ones; yyz2-c21u08's 30 cores alone finish them about
   00:30 PST 12-16. The ex5 pair's two 14-core blocks on yyz2-c31u02 (about 07:45 PST 12-15) take ex4 s46 at its next
   forward boundary: the TIME note of 12:46 PST says so; a word against it from the coordinator wins. yyz2-d35u02 only
   after the relayed word of the serving project.
3. Post a `TIME a-fl author refs:` note with the rates on the new cores (told: firm dates about 01:00 PST 12-15).
4. ex4 s45's R: decode (AUTHOR.md), then the first control: three `calib` runs and `eps` for ex4-s45 (kept, never written
   over). The addendum (`freeze`) waits for all six; no `case` run and no A-R figure before it. No verdict of ours.
5. Rows and the addendum go to ltx-rt-mac only as `ttp note --reply <a note id of theirs>`: their last one is
   ea34e6db1dfd6bb1 (our reply to it is 769b46d290e0d708), or a newer note of theirs if one has come.

## State at 14:45 PST 12-14 (run 7526 hand-off; this section wins over the ones above)

Order of 14:25 PST (urgent): yyz2-d30u08 was power-cycled 14:12 PST by its broker's recovery; read all six renders, start
the dead ones again, stop or move nothing that runs. Details and the table: `author/AUTHOR.md` section 11.

- Dead: ex2 s45 and ex2 s46 (yyz2-d30u08), both in forward 1 at block 20/50, no forward saved. Started again from the
  beginning 14:30 PST on the same box: detach `ref-ex2-s45r` (CPUs 4-17) and `ref-ex2-s46r` (CPUs 18-31) of run 7526,
  14 threads each. yyz2-d26u08 had no free cores (load 42, tasks 1841 and 1870). Ledger #10671 (and #10536).
- Alive, untouched: ex4 s45 (yyz2-c21u08, forward 3 block 28/50 at 14:36 PST, 147-178 s a block), ex4 s46 (yyz2-c21u08,
  6 threads, forward 1 block 12/50 at 14:07 PST, 539 s a block), ex5 s45 and s46 (yyz2-c31u02, forward 1 block 48/50 at
  14:27 PST, 285 s a block).
- yyz2-d30u08 is a poor place: the quiet kit holds our renders in state T during every device job. Its pause log has
  9416 s of pauses in 10:00-14:00 PST; the old ex2 s45 made 20 blocks in 14,075 s (704 s a block). At that rate the
  pair needs about 58 h there.
- Dates sent 14:41 PST (note d234ccd3c98fc17d to ltx-rt-mac, reply to ea34e6db1dfd6bb1, and the project note): ex4 s45
  21:45-23:30 PST 12-14; ex5 pair 10:30-12:00 PST 12-15; ex4 s46 11:45-13:15 PST 12-15; all six 16:00-17:30 PST 12-15
  if the ex2 pair starts on yyz2-d35u02 this afternoon, else 23:00 PST 12-15 to 02:00 PST 12-16.
- Obligation o937: progress recorded 14:42 PST.

Wake: `bash tt-project/t1895/probe1895.sh 1797319800` (a render ended, or 23:30 PST 12-14), or the coordinator's update
with the serving project's 'timed part done' note for yyz2-d35u02. At the wake:
1. Read all six (`bash tt-project/t1895/author/stage1895a.sh status <host>`).
2. yyz2-d35u02 released by the relayed note: remove our stop file there, start the ex2 pair from the beginning
   (`CPUS=4-17 THREADS=14 ... chain1895a.sh ex2 45`, `CPUS=18-31` for seed 46, as on yyz2-d30u08; ledger entry). Then
   put the stop file on yyz2-d30u08 so its two copies leave after forward 1 (a spare `forward00.pt`), or leave them as
   spares. Check first whether device jobs on yyz2-d35u02 pause renders too (its quiet kit's pause.log).
3. ex4 s45 ended (yyz2-c21u08's CPUs 8-31 free): put the stop file on yyz2-c21u08 so ex4 s46 leaves at its next forward
   boundary (forward 2 saved about 03:20 PST 12-15), then start it again with `CPUS=0,3-31 THREADS=28` (resumes from
   the saved forward). Never stop it inside a forward. If yyz2-d35u02 is not released by then, the ex2 pair starts on
   yyz2-c21u08 CPUs 8-19 and 20-31 instead (section 10) and ex4 s46 keeps its 6 cores.
4. yyz2-c31u02's cores after the ex5 pair (about 10:30-12:00 PST 12-15): ask before using them.
5. ex4 s45's R: decode (AUTHOR.md), three `calib` runs and `eps` for ex4-s45. `freeze` waits for all six; no `case` run
   and no A-R figure before it. No verdict of ours. Rows go to ltx-rt-mac only as `ttp note --reply <their note id>`.
6. Dates moved again: a note starting `ROWS arm A protocol, times:` under 900 characters; `ttp obligation progress o937`.

## State at 15:55 PST 12-14 (run 7543 hand-off; this section wins over the ones above)

Wake reason: the 14:50 and 15:46 PST updates. Nothing was started, stopped or moved on any box in this run.

Reads of 15:48-15:52 PST 12-14, all six author fp32 renders alive, none on the project host:

| case | box, CPUs | state | rate |
| --- | --- | --- | --- |
| ex4 s45 | yyz2-c21u08, 8-31, 24 threads, pid 3430289 | 2 forwards saved; forward 3 block 44/50 at 15:31 | 182 s a block until 15:12, 285 s since |
| ex4 s46 | yyz2-c21u08, 0,3-7, 6 threads, pid 2961147 | forward 1 block 24/50 at 15:44 | 298 s a block |
| ex5 s45 | yyz2-c31u02, 14 threads | 1 forward saved; forward 2 block 12/50 at 15:32 | 281 s a block |
| ex5 s46 | yyz2-c31u02, 14 threads | 1 forward saved; forward 2 block 16/50 at 15:48 | 265 s a block |
| ex2 s45r, s46r | yyz2-d30u08, 4-17 / 18-31, 14 threads each | forward 1 block 4/50 at 15:22 (2297 s) | 574+ s a block, paused in device jobs |

- Cause of ex4 s45's slowdown: task 1917's `ref1917.py` (pid 3704104) runs on CPUs 40-63 of yyz2-c21u08 since about
  15:14 PST, the second hardware threads of cores 8-31, by the coordinator's decision (15:46 PST update).
- yyz2-c21u08: load 54, not rebooted; its broker holds the box for chip 0's recovery, which may end in a power cycle
  (cost: up to one forward of each ex4 render; restart from the last saved forward).
- yyz2-d35u02 at 15:50 PST: load 4.7, 64 CPUs, 136 GB free on /mnt/raid, our `stop` file in place, the serving
  project's broker job 156 still running, no copy of task 1917's run there yet. No timed-part-done note relayed yet.

Dates (PST), sent 15:53 PST as project note `ROWS arm A protocol, times:` (852 characters; an earlier copy of 919
characters went out a minute before, same dates) and to ltx-rt-mac as reply c507e6d077814859 to its note ea34e6db1dfd6bb1:
- ex4 s45: 00:15-04:30 12-15 (was 21:45-23:30 12-14). Early end if task 1917's run leaves the sibling threads after
  its first forward, late end if it stays.
- ex4 s46: 09:00-14:45 12-15 (it takes s45's cores, `CPUS=0,3-31 THREADS=28`, at its next forward boundary after s45 ends).
- ex5 pair: 10:00-11:30 12-15.
- ex2 pair and all six: 16:00-17:30 12-15 if the serving project's note comes by about 18:00 PST 12-14 (about 23.5 h
  at 275 s a block, 14 threads each), one hour later per hour after; without yyz2-d35u02 01:00-06:00 12-16.
- No R is finished: no D-R or A-R figure, no verdict.

Changed in this run (project root, committed with tp-commit):
- `probe1895.sh`: a dead render (`ttp detach --check` rc 4, e.g. after a reboot) now counts as ended and wakes the
  task; the wait line names the new date. `retry_when`: `bash tt-project/t1895/probe1895.sh 1797337800` (04:30 PST 12-15).
- `author/box-yyz2-d35u02.env`: ready for the ex2 pair (`MAXLOAD=45`, `ONE=0`, `FETCH=0`). Not on the box yet.

Next wake, in this order:
1. Status of all six first: `bash tt-project/t1895/author/stage1895a.sh status <host>` for yyz2-c21u08, yyz2-c31u02,
   yyz2-d30u08. A dead one restarts from its last saved forward on its own box (never the project host).
2. Only if the coordinator relayed the serving project's timed-part-done note for yyz2-d35u02: read its load and
   the CPUs task 1917's copy is pinned to; `stage1895a.sh base yyz2-d35u02`; `stage1895a.sh seed yyz2-d35u02 ex2`;
   tell the serving project (`ttp note --to sulphur`) which processes these are and that they pause on its word;
   remove our `stop` file there; start
   `ttp detach --remote yyz2-d35u02 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex2-s45 -- env CPUS=<14 free cpus> THREADS=14 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex2 45`
   and the same for seed 46 (at most 28 cores together); `ttp machines change add yyz2-d35u02 ...`; put the new
   names in `probe1895.sh`'s LIST. Only once the new pair runs: end the two yyz2-d30u08 copies by their own stop
   (the `stop` file there, at a forward boundary; never by name or pattern). A saved forward there is copied over first.
3. ex4 s45 ended: decode R (AUTHOR.md), three `calib` runs and `eps` for ex4-s45. Put the `stop` file on yyz2-c21u08
   so ex4 s46 leaves at its next forward boundary, then restart it with `CPUS=0,3-31 THREADS=28`. If yyz2-d35u02 is
   still closed then: the ex2 pair starts on yyz2-c21u08 CPUs 8-19 and 20-31 and ex4 s46 keeps its 6 cores.
4. yyz2-c31u02's cores after the ex5 pair: nothing new there before Quad's free note (passed by the coordinator).
5. `freeze` waits for all six; then the `case` runs and `ROWS a-fl acceptance author:` to ltx-rt-mac by `--reply`.
   No verdict of ours.
6. A date moves: a new `ROWS arm A protocol, times:` note under 900 characters (check with `wc -m`) and the same
   to ltx-rt-mac; `ttp obligation progress o937` at least every 2 h.

## State at 16:15 PST 12-14 (run 7548 hand-off; this section wins over the ones above)

Wake reason: the urgent update with the serving project's timed-part-done note for yyz2-d35u02 (its note
e00c88e630486bb4) and the owner's agent's condition (message id 6111: only cores the serving worker does not use,
and tell the serving project first). Nothing was started, stopped or moved on any box in this run.

yyz2-d35u02, read 16:07-16:08 PST (read only: `taskset -cp`, `ps -L -o psr` on the worker's pid):
- 32 cores, 2 threads each (CPU n and n+32 are one core).
- The serving worker `ltx_server.worker` (pid 1302645, user ltx-host, 264 threads) is allowed on CPUs 0,3-31 and its
  threads run across all of them. Cores 1-2 carry the storage client (two wekanode slots at 100%).
- Task 1917's CPU copy (`ref1917.py`, pid 1291347) is pinned to CPUs 40-63, the second threads of cores 8-31.
- So no whole core lies outside the worker's set (step 3 of the update, not step 2): the ex2 pair did not start
  there, our `stop` file stays, the pair stays on yyz2-d30u08. Told the serving project (note 0cef5b983c66f287, reply
  to e00c88e630486bb4): nothing asked; if it offers whole cores (both threads) it names them in that thread. Its
  answer reaches this task only through the coordinator. Never share a core with task 1917's run there.
- Finding for the coordinator (project note `FINDING yyz2-d35u02 cores`): task 1917's copy shares 24 physical cores
  with the serving worker. Not ours to touch.

Reads of 16:02-16:09 PST, all six author fp32 renders alive (`probe1895.sh` rc 1):

| case | box, CPUs | state | rate |
| --- | --- | --- | --- |
| ex4 s45 | yyz2-c21u08, 8-31, 24 threads | 3 forwards saved at 16:02 (forward 3: 154 min) | 285 s a block beside task 1917's run: 3.96 h a forward |
| ex4 s46 | yyz2-c21u08, 0,3-7, 6 threads | forward 1 block 24/50 at 15:44 | 298 s a block: 4.14 h a forward |
| ex5 s45 | yyz2-c31u02, 14 threads | forward 2 block 16/50 at 15:50 | 270 s a block |
| ex5 s46 | yyz2-c31u02, 14 threads | forward 2 block 20/50 at 16:08 | 294 s a block |
| ex2 s45r, s46r | yyz2-d30u08, 4-17 / 18-31, 14 threads each | forward 1 block 8/50 at 15:50 | 420 s a block: 5.8 h a forward |

Dates (PST), sent 16:09 PST as project note `ROWS arm A protocol, times:` (796 characters) and to ltx-rt-mac as
reply f5cd5112a5cf7510 to its note ea34e6db1dfd6bb1 (`--reply d234ccd3c98fc17d` is refused: that id is our own note):
- ex4 s45: 03:30-04:30 12-15.
- ex5 pair: 09:30-11:30 12-15.
- ex4 s46: 14:30-16:30 12-15 (stays on its 6 cores).
- ex2 pair and all six: 21:30 12-15 to 02:00 12-16, with the pair moved to ex4 s45's 24 cores on yyz2-c21u08
  (CPUs 8-19 and 20-31) at about 04:15 12-15, continued from its last saved forward (2 saved by then; the forward in
  progress on yyz2-d30u08 is lost, about 2 h). Without that move 01:30-06:00 12-16.
- No R is finished: no D-R or A-R figure, no verdict.

`probe1895.sh`: wait line now names 03:30-04:30 PST 12-15. `retry_when`: `bash tt-project/t1895/probe1895.sh 1797337800`.

Next wake, in this order:
1. Status of all six first (`stage1895a.sh status <host>` for yyz2-c21u08, yyz2-c31u02, yyz2-d30u08). A dead one
   restarts from its last saved forward on its own box (never the project host; nothing new on yyz2-d26u08, where
   Quad's kill repro may take the box down from about 17:20 PST 12-14; nothing on yyz2-d35u02).
2. ex4 s45 ended: decode R (AUTHOR.md), three `calib` runs and `eps` for ex4-s45. Then the ex2 pair moves to
   yyz2-c21u08: read its load and what task 1917's run holds; `stage1895a.sh seed yyz2-c21u08 ex2`; copy each ex2
   render's saved forwards from yyz2-d30u08 first; start `ref-ex2-s45` with `CPUS=8-19 THREADS=12` and
   `ref-ex2-s46` with `CPUS=20-31 THREADS=12` as `ttp detach --remote yyz2-c21u08 --dir .../detach` jobs
   (`MAXLOAD` in box-yyz2-c21u08.env raised for three renders); only once the new pair runs, end the two
   yyz2-d30u08 copies by their own stop (the `stop` file there; never by name or pattern); put the new names in
   `probe1895.sh`'s LIST. ex4 s46 keeps its 6 cores. If the serving project has named whole cores on yyz2-d35u02
   by then (relayed by the coordinator), weigh them against this plan.
3. yyz2-c31u02's cores after the ex5 pair: nothing new there before Quad's free note; task 1917 has the first claim.
4. `freeze` waits for all six; then the `case` runs and `ROWS a-fl acceptance author:` to ltx-rt-mac by `--reply`.
   No verdict of ours.
5. A date moves: a new `ROWS arm A protocol, times:` note under 900 characters (`wc -m`) and the same to
   ltx-rt-mac (`--reply ea34e6db1dfd6bb1`); `ttp obligation progress o937` at least every 2 h.

## State at 16:20 PST 12-14 (run 7551 hand-off; adds to the 16:15 PST section, which still holds)

- Run 7548's hand-off was refused: its `waiting_for` named other projects' notes (the serving project's answer,
  Quad's free note), which reads as a wait on a reply. The wait is on our own six detached renders only: keep
  `waiting_for` to them, `wait_kind` self, `retry_when` `bash tt-project/t1895/probe1895.sh 1797337800`
  (cap 04:30 PST 12-15). Notes of other projects reach this task through the coordinator's updates, never as a wait.
- 16:18 PST: `probe1895.sh` rc 1, all six author fp32 renders alive. Nothing started, stopped or moved in run 7551.
- Dates unchanged from 16:09 PST (note `ROWS arm A protocol, times:`; ltx-rt-mac reply f5cd5112a5cf7510).
- Next wake: the list "Next wake, in this order" of the 16:15 PST section.

## State at 05:05 PST 12-15 (run 7653; this section wins)

Budget: the task had about $27 left at 05:05 PST for this run's end and every later wake. Plan two wakes at most: one
at the cap (16:00 PST 12-15: dates), one when the watch ends (freeze, case rows, notes, receipt). Keep each cheap.

Done in run 7653:
- ex4 s45's author clip R exists on yyz2-c21u08 (`$T/ref-ex4-s45`): six forwards (149, 131, 154, 228, 232, 234 min), final
  latents 03:35 PST (sha256 23b001b5caa7598f), decode 69 min, 243 frames + authors-export.mp4 + record.json + DONE at
  04:46 PST 12-15, chain rc 0.
- Decision (differs from the plan of run 7551): the ex2 pair stays on yyz2-d30u08 (14 threads each, about 248 s a block);
  ex4 s46 gets the 30 cores on yyz2-c21u08 (CPUs 0,3-31) once its forward 2 is saved (about 06:00 PST): detached job
  `ref-ex4-s46d` (run 7653, `author/swap1895a.sh`, ledger entry 10785 on yyz2-c21u08) wrote our non-empty `$T/stop` at
  04:47 PST, waits for the old process (pid 2961147) to leave, removes the stop file and execs
  `CPUS=0,3-31 THREADS=30 WAIT_MIN=20 chain1895a.sh ex4 46`. The job `ref-ex4-s46d` is then the render's job.
- Dates told 04:50 PST (project note and reply 3bd01431851c0609 to ltx-rt-mac): ex4 s45 05:00-06:45; ex5 pair 10:00-13:00;
  ex4 s46 14:30-19:30; ex2 pair 15:10-17:40; all six 15:30-20:00 PST 12-15. o937 progress recorded 04:50 PST.
- `author/calib1895a.sh` (new): the D-R calibration, model-free. `watch "CASE:HOST ..."` runs on the project host as
  detached job `calib-watch3` of run 7653 (`--step none`, nice 19; log and rc in state/runs/7653/). For each case whose
  render has DONE + 243 frames + export: sha256 list `R.sha256` in the render's folder, copy of R (frames,
  authors-export.mp4, record.json) to `yyz2-d30u08:$K/author/<case>/R` (264 MB; about 4 min a case from another box),
  three `acc1895author.py calib` runs + `eps` there (`calib1895a.sh box CASE`, nice 19, 4 threads, started under
  `ttp lock --cpu yyz2-d30u08` or without it after 5 min; log `box.log`), records pulled to
  `/home/smarton/fasth3/data/t1895-author/rows/<case>/` (calib1-3.json/.txt, eps.json, eps.txt, SHA256, R.sha256,
  FACTS.txt), one `ttp note` and one o937 progress line a case. A failure writes `rows/<case>/FAILED` (reason inside;
  delete it and start the watch again after the fix). About every 2 h it records an o937 progress line from each
  run.log (`calib1895a.sh status "CASE:HOST ..."` prints the same line by hand, read only). Nothing is written over.
  `freeze` and `case` are done by `author/final1895a.sh` (below).
- `probe1895.sh <epoch>`: wakes on the watch's end, a FAILED file, a dead render job (detach check rc 4) or the epoch;
  a render's good end alone does not wake. Cap used: 1797379200 (16:00 PST 12-15).

State at 05:12 PST 12-15 (end of run 7653):
- ex4-s45's control is calibrated (05:05 PST): three runs on identical bytes, all values identical, nothing pending,
  every margin 0 (`rows/ex4-s45/eps.json`, receipt sha256 1dea011f3f4631b8). D-R of ex4-s45, lossless: RGB PSNR mean
  28.139 dB, minimum 21.229 dB at frame 231; luma PSNR 28.057 / 21.044 dB; luma PCC 0.977932 / 0.902402. Delivered:
  RGB PSNR 27.998 / 21.215 dB; luma PSNR 28.050 / 21.053 dB; luma PCC 0.977540 / 0.902267. One calibration run takes
  about 32 s; a case about 2 min after its 4 min copy. No A-R figure exists.
- `calib-watch` and `calib-watch2` were stopped by me (occupancy gate; older code); `calib-watch3` is the watch.
- `author/final1895a.sh` (new): detached job `final-wait` of run 7653 (`--step none`, nice 19). Every 5 min it looks
  for six clean `rows/<case>/eps.json` (three runs, identical, nothing pending); then on yyz2-d30u08
  (`final1895a.sh box`, under `ttp lock --cpu` or without it after 5 min, nice 19, 4 threads): `freeze` to
  `$K/RULE-v2-author.json` (once, never written over), `case` for the six cases to `$K/author/final/<case>.json`
  and `.txt`; it pulls them to `/home/smarton/fasth3/data/t1895-author/rows/final/` and writes `FINAL.txt` there (the
  tool's result line per case, the D-R and A-R rows, each gate that is not a pass). It posts nothing. A control
  that is not clean ends it with rc 6 and a STOP line in `state/runs/7653/final-wait.log`.
- Ledger entries: 10785 on yyz2-c21u08 (the swap of ex4 s46 to 30 threads), 10790 on yyz2-d30u08 (copies and
  calibration runs; self-closed).
- `probe1895.sh <epoch>` now wakes on: `final-wait` ended (check rc 0 or 4), the watch ended with fewer than six
  controls, a FAILED file, a dead render job, or the epoch. Cap used: 1797395400 (20:30 PST 12-15).

Next wake:
1. `tail -n 5 tt-project/state/runs/7653/final-wait.log`; `cat /home/smarton/fasth3/data/t1895-author/rows/final/FINAL.txt`;
   `tail -n 20 tt-project/state/runs/7653/calib-watch3.log`; `ls /home/smarton/fasth3/data/t1895-author/rows/*/`;
   `bash tt-project/t1895/author/calib1895a.sh status "ex5-s45:yyz2-c31u02 ex5-s46:yyz2-c31u02 ex2-s45:yyz2-d30u08 ex2-s46:yyz2-d30u08 ex4-s46:yyz2-c21u08"`.
2. A FAILED file: read it, fix, delete it, start the watch again (same launch line, a new name, and that name in the probe).
   `final-wait` ended with a STOP: read its log; after the fix start it again under a new name (and that name in the probe).
3. A date moved against the 04:50 PST note: a new `ROWS arm A protocol, times:` note under 900 characters and the same
   by `ttp note --reply ea34e6db1dfd6bb1`.
4. FINAL.txt is here: `ROWS a-fl acceptance author:` note under 900 characters + the same by
   `ttp note --reply ea34e6db1dfd6bb1` (rows and pass or miss by the frozen rule; no verdict of ours),
   `ttp obligation receipt o937` (six references exist, each with its sha256 list `R.sha256`), hand-off done with the
   chat message. By hand, if `final-wait` did not do it: on yyz2-d30u08, in `$K/author`,
   `$PY $K/acc1895author.py freeze ex4-s45/eps.json ex4-s46/eps.json ex2-s45/eps.json ex2-s46/eps.json ex5-s45/eps.json ex5-s46/eps.json $K/RULE-v2-author.json`,
   then per case `case CASE D.yuv A.yuv D.mp4 A.mp4 $K/author/CASE/R/frames $K/author/CASE/R/authors-export.mp4 OUT.json $K/RULE-v2-author.json`
   (A = the same name with `-d0`).
5. Nothing new on yyz2-c31u02, yyz2-d26u08, yyz2-d35u02; no device job is needed.

## State at 05:30 PST 12-15 (run 7658; this section wins)

- Woken by the probe: both ex2 render jobs on yyz2-d30u08 dead. Cause: the box restarted (`uptime -s` 13:16:38 UTC =
  05:16:38 PST 12-15; last render log line 04:59 PST; the watch log shows the route refused, then "System is booting
  up"). Not our reset; cause not established (a tray reliability job of t15904-broker, another project's, ran there
  right after the boot: an observation, not a cause).
- ex2 s45 and s46 started again 05:21 PST from saved forward 3 (forward00-02.pt read back; log: "saved forwards: 3"),
  same cores as before: detach `ref-ex2-s45s` (`CPUS=4-17 THREADS=14`) and `ref-ex2-s46s` (`CPUS=18-31 THREADS=14`),
  run 7658, ledger entry 10798. About 67 min of forward 4 lost each. `ttp detach --remote` jobs do not start again by
  themselves after a reboot (the `.boot` file is only the boot id for the check).
- Probe list now names the `s` jobs (run 7658). `calib-watch3` and `final-wait` (run 7653) are alive; the watch also
  records o937 progress about every 2 h. No FINAL.txt, no freeze, no A-R figure.
- Others at 05:19 PST: ex4 s45 done (calibrated); ex4 s46 forward 2 block 44/50, swap job `ref-ex4-s46d` waits for
  the boundary (about 05:55 PST), then 30 threads; ex5 pair forward 5 block 36/50 on yyz2-c31u02.
- Dates told 05:25 PST (project note; reply d231a197b12175ef to ltx-rt-mac): ex5 pair 10:30-13:00; ex4 s46
  14:30-19:30; ex2 pair 16:45-19:15; all six 17:00-20:00 PST 12-15; freeze and A-R rows within about 1 h of the
  sixth. o937 progress recorded 05:25 PST.
- Next wake: as the "Next wake" list of the 05:05 PST section. A dead render: start it again from its saved forward
  with a new detach name (`...t`), put the name and this run's number in the probe list, ledger entry, new dates.
  When `rows/final/FINAL.txt` exists: the `ROWS a-fl acceptance author:` note, its copy to ltx-rt-mac
  (`--reply ea34e6db1dfd6bb1`), `ttp obligation receipt o937`, hand-off done with all seven cells.
- 05:27 PST (run 7658), coordinator update of 05:24 PST: the box was power-cycled twice by its own broker 05:13-05:16
  PST; no FastH3 job caused it. Checked after it: ex4-s45 files intact on the project host (SHA256 ok) and on
  yyz2-d30u08 (R with 243 frames, calib1-3, eps.json); swap job `ref-ex4-s46d`, `calib-watch3`, `final-wait` running;
  ex5 pair at forward 5 block 40/50. Note `ROWS a-fl acceptance author, times:` sent, its copy to ltx-rt-mac by
  `--reply ea34e6db1dfd6bb1`. The wake stays on the probe (cap 20:30 PST 12-15).

## State at 10:50 PST 12-15 (run 7675; this section wins over every earlier one)

**yyz2-d30u08 and yyz2-d35u02 are no longer ours** (owner's word through the owner's agent, message id 6290,
09:52 PST 12-15; user's message id 6293). No connection of any kind to either box, also not through a sibling
box; no new host key; their ledger entries stay as they are; nothing is asked of the data centre or Prodia.
Every script here that connects to yyz2-d30u08 now stops at its second line (fetch1895.sh, console1895.sh,
stage1895.sh, chain1895.sh, author/calib1895a.sh, author/final1895a.sh); author/stage1895a.sh no longer takes
the two boxes. `calib-watch3` and `final-wait` (run 7653) are stopped. No process of ours names either box.

### Lost with yyz2-d30u08
- both ex2 author renders (s45, s46) with their three saved forwards each: no copy existed elsewhere;
- the lossless frames (`.yuv`) and sound (`.audio.npy`) of all 12 cohort clips (6 dense, 6 arm A);
- the device kit and tree (`/mnt/raid/smarton/fasth3-d30u08/t1895`), the calibration and final rig, the box's
  copy of R of ex4 s45.

### Held on the project host (blx04)
- `/home/smarton/fasth3/data/flash-sol/a-fl-acceptance/`: the 12 delivered mp4s of the cohort (clips/), their
  box hashes (`box-sha256.txt`), MANIFEST.json, RULE.json, RULE-v2.json, COHORT.frozen, FIXTURES.json, cal/,
  cal-v2/, rows/ and rows-v2/ (the six frozen pair records each), frames/ (start and last pictures), jobs/, scorer/.
- `/home/smarton/fasth3/data/t1895-author/`: inputs, the two noises, the text states of ex2, ex4, ex5, the tree
  bd5ff4ccf50e, rows/ex4-s45/ (calib1-3.json, eps.json, FACTS.txt, R.sha256), and from this run
  `state/<case>/` (the per-forward copies, each with a SHA256 list).
- R of ex4 s45 in full is on yyz2-c21u08: `/mnt/raid/smarton/fasth3-t1895/ref-ex4-s45` (DONE).

### Renders now (authors' fp32, CPU only)
| case | box, job (run) | CPUs, threads | state at 10:40 PST |
| --- | --- | --- | --- |
| ex4 s45 | yyz2-c21u08 | - | DONE, calibrated |
| ex4 s46 | yyz2-c21u08, `ref-ex4-s46d` (7653) | 0,3-31, 30 | forward 3 of 6, block 24/50 at 10:22 PST; forwards 0-1 copied here |
| ex2 s45 | yyz2-d26u08, `ref-ex2-s45u` (7675) | 0,3-16, 15 | restarted from forward 1 at 10:39 PST |
| ex2 s46 | yyz2-d26u08, `ref-ex2-s46u` (7675) | 17-31, 15 | restarted from forward 1 at 10:39 PST |
| ex5 s45 | yyz2-c31u02, job dead (Quad's reboot about 10:27 PST) | was 4-17, 14 | forwards 0-5 + final latents saved on the box, no decode |
| ex5 s46 | yyz2-c31u02, job dead (same reboot) | was 18-31, 14 | forwards 0-5 + final latents saved on the box, no decode |

Check a job: `tt-project/harness/bin/ttp detach --check --host <box> --mirror tt-project/state/runs/<run>
/mnt/raid/smarton/fasth3-t1895/detach/<job>` (0 ended well, 1 running, 4 dead, 255 no ssh).
yyz2-d26u08: rig `/mnt/raid/smarton/fasth3-t1895` (ledger 10481), caches under `/home/smarton/fasth3-t1895/home`
(ledger 10825; `/mnt/raid/smarton/fasth3-t1895/home` is a link to it), venv and source read from task 1841's
folder `/home/smarton/fasth3-t1841` (read only). The box is also the checks spill host; weka has CPUs 1-2.
yyz2-c21u08: Quad's task 15905 holds the box's lock since 04:25 PST: nothing new can start there.

### Copy rule (from this run on, all renders)
`author/copy1895a.sh` runs detached on the project host as `copy1895` of run 7675 (log and rc in
`tt-project/state/runs/7675/`). Every 10 minutes it reads `author/copy1895a.list` (lines `HOST CASE`) again,
hashes on the box the saved states not yet here, copies them (resumable) to
`/home/smarton/fasth3/data/t1895-author/state/<case>/` and checks the sha256 here. **A render that moves box:
change its line in the list**, no restart. A file `state/copy.stop` ends it. It reads the boxes only.
To restart a render from a copy: `rsync` `state/<case>/forward??.pt` (and the final latents) into
`/mnt/raid/smarton/fasth3-t1895/ref-<scene>-s<seed>/` on the new box, check them against `state/<case>/SHA256`,
then `chain1895a.sh <scene> <seed>` resumes after the newest saved forward.

### Next steps, in order
1. **On the coordinator's word that yyz2-c31u02 is free** (Quad's power test, 10:25 to about 12:30 PST; nothing
   new there before that word, and task 1917 has a claim on its cores too): restart the two ex5 decodes there, the
   states are on the box. Cores 4-5 and 36-41 stay free for the push-check stage:
   `ttp detach --remote yyz2-c31u02 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex5-s45c -- env CPUS=6-17
   THREADS=12 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex5 45` and `ref-ex5-s46c` with
   `CPUS=18-31 THREADS=14 ... ex5 46`. About 2 h. Add the two jobs to `probe1895.sh`'s list (run id of that run).
   If the box stays closed and the ex5 states are copied here (`state/ex5-s4?/`): a decode may run on another
   box at once, but only yyz2-d26u08 has our rig and its cores hold the ex2 pair.
2. **ex2 s46 to more threads**: at the free word, if cores are left on yyz2-c31u02 after step 1 and task 1917,
   or on yyz2-c21u08 once ex4 s46 has ended (about 18:00 PST; `ttp lock --cpu yyz2-c21u08` only to start, never
   wait over 5 minutes): copy its saved forwards from `state/ex2-s46/` there, start the replacement with 30
   threads, and only then stop the yyz2-d26u08 job (`ttp detach --stop`); then give ex2 s45 the freed cores at
   its next forward boundary (a non-empty `stop` file in its folder makes it leave after the forward; restart
   it with `CPUS=0,3-31 THREADS=30`). At 15 threads a forward takes about 3.5 h (measured: 30 threads 101-115
   min, 24 threads 131-149 min).
3. **Calibration and final step need a new home** (both ran on the lost box). `acc1895author.py` needs numpy
   and PyAV: the authors' venv on yyz2-c21u08 or yyz2-d26u08 has both; on the project host only through
   `tt-project/harness/bin/fasth3-cpu`. Its two representations:
   - delivered encode (our mp4 against R's `authors-export.mp4`): everything needed is on the project host;
   - lossless (our `.yuv` against R's PNG frames): **the `.yuv` are lost**. They can only come back from a device:
     the 12 clips made again on yyz2-c21u08 through its broker (jobs of at most 600 s, preemptable; source
     bd5ff4ccf50e with task 1882's driver patch; kit `box/` staged by a re-homed `stage1895.sh`). Before any
     use, the sha256 of each re-made delivered mp4 must equal `box-sha256.txt`; if one differs, say so to
     ltx-rt-mac and do not use it: ltx-rt-mac decides. `calib` also checks D's bytes against `rows-v2/<case>.json`.
   The frozen rule is not rewritten; rows that cannot be made stay PENDING with the reason.
4. After each render's good end: touch `rows/<case>/ENDED-SEEN` once it is read (the probe then stops waking on
   it), pull its `R.sha256`, calibrate it (three runs), `eps`; after all six: `freeze`, the six `case` records,
   the rows note to ltx-rt-mac (no verdict of ours), receipt for obligation o937.

### Times sent at 10:39 PST (own log, and to ltx-rt-mac as a reply to ea34e6db1dfd6bb1, filed f407cfc57e5d5815)
ex5 pair 2 h after the free word (about 14:30 PST 12-15); ex4 s46 18:00 PST 12-15; ex2 pair and all six
10:00 PST 12-16, or about 03:00 PST 12-16 if ex2 s46 gets 30 threads at the free word; freeze 2 h after all six;
A-R rows on the delivered encode 3 h after all six; lossless rows wait on the clips made again on a device.

### Wake
`bash tt-project/t1895/probe1895.sh <epoch>`: wakes on a FAILED file, a listed render job ended or dead (ex4 s46,
ex2 pair), the copy job ended, or the epoch (12:45 PST 12-15 = 1797367500 as the fallback for the free word).

## Addendum 10:55 PST 12-15 (run 7675, after the coordinator's update of 10:46 PST; adds to the 10:50 PST section and wins where they differ)

- Copy job is `copy1895b` (run 7675, project host), not `copy1895`: `copy1895a.sh` now gives a box at most one failed
  try a round (10 min). Its list is `author/copy1895a.list`; a render that moves box = change its line. States land
  in `/home/smarton/fasth3/data/t1895-author/state/<case>/` with a `SHA256` file (`CASE FILE SHA256 HOST UNIX`).
- yyz2-c31u02: NOTHING of ours starts there before the coordinator passes on Quad's free note (window about 10:25 to
  12:30 PST; "A box that answers ssh inside the window is not free"). Only file copies (the copy job). After the
  free note only cores 6-31 (4-5 and 36-41 stay free): `CPUS=6-17 THREADS=12 ... chain1895a.sh ex5 45` as
  `ref-ex5-s45c`, `CPUS=18-31 THREADS=14 ... chain1895a.sh ex5 46` as `ref-ex5-s46c` (decode only, about 2 h), by
  `ttp detach --remote yyz2-c31u02 --dir /mnt/raid/smarton/fasth3-t1895/detach`. ex2 s46 may move onto those cores
  only after the ex5 decodes end (replacement first, then stop the yyz2-d26u08 job). If the box does not come back:
  the ex5 decode on another box from the copied states (say so in a ROWS note). Task 1917's cut run restarts there
  at the free note as well.
- Ledger #10825: yyz2-d26u08 `/home/smarton/fasth3-t1895` (expires 2026-12-22).

### Lossless clips made again (update's step 5; nothing staged or sent yet at 10:55 PST)
Only through the broker on yyz2-c21u08, at most 600 s, `templates/device-lint.sh` first, a two-line ROWS note with
the plan before the first device job (not waited on). Findings:
- `box/job1895.sh` knows both lanes by hostname (line 70-73: bh-glx-803-c21u08 -> `/mnt/raid/smarton/fasth3-c21u08`),
  so it runs unchanged on yyz2-c21u08. `box/r1895.sh` is hard-wired to the lost lane (`T=/mnt/raid/smarton/fasth3-d30u08`):
  it needs a copy with the c21u08 lane; `stage1895.sh` and `chain1895.sh` as well (they carry a STOP guard now).
- The c21u08 lane has READY, `build-a29b7b89691c`, `t1847/job.env`; MISSING: `t1847/tree-bd5ff4ccf50e` (job1895.sh
  line 191: `W=$T/t1847/<T1593_TREE>`) and the kit in `t1895/` (empty). The tree is made by
  `git archive bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae models tests tt_py_test_utils_common conftest.py pytest.ini`
  plus a `COMMIT` file (as `tt-project/t1593/stage1593.sh tree` does), rsynced to the lane's `t1847/`.
  /mnt/raid there is 96% full (37 G free); the 12 lossless clips need about 4.5 GB.
- Hash check first: each frozen clip's sidecar json (project host, `a-fl-acceptance/`) holds `frames_sha256` and
  `audio_sha256`; a re-made `.yuv` is the frozen clip only if its sha256 equals `frames_sha256`, and the mp4 only if
  it equals `box-sha256.txt`. Equal: use them. Not equal: rows to ltx-rt-mac, which decides; do not use them.
- Order: one scene first (ex4: warm clip, then D and A of seeds 45 and 46), check the hashes, then ex2 and ex5.

## Addendum 11:05 PST 12-15 (run 7675): the cohort clips made again on yyz2-c21u08, the rows rig's new home

This section wins over earlier ones where they differ.

**Staged on yyz2-c21u08** (ledger #10826, ends 2026-12-22): `stage1895c.sh` put `t1847/tree-bd5ff4ccf50e` (14915 files,
list sha256 ed7304a5cd7a..., equal on the box) and the kit in `/mnt/raid/smarton/fasth3-c21u08/t1895` (18 files, list
sha256 774c3f755536...). The frozen clips ran with tree bd5ff4ccf50e on build-a29b7b89691c; the same pair is used
(`fasth3-build --key` of that commit gives 7521c0d87053, one tt_metal file apart: not used, the first jobs did not either).

**Plan note** to ltx-rt-mac before the first device job: c95995f52a5addbb (sent as `ttp note --reply 72d013482ae29cd5`;
plain `--to ltx-rt-mac` is refused on this machine). Rule in it: a re-made clip is used only if the sha256 of its frames
equals the frozen record's `frames_sha256` and its mp4 equals the frozen mp4; else the rows go to ltx-rt-mac, which decides.

**Chain** `chain1895c.sh` (detached as `chain1895d` in run 7675; the first start `chain1895c` sent nothing: the tag loop
was not word-split, fixed in f2b7fbdc4201). Per scene (ex4, ex2, ex5): one broker job through
`templates/broker-box/send.sh run yyz2-c21u08 1895 <scene>m 570 ...` (suffixes m n o on a resend), then
`check1895c.sh <scene>`: writes `a-fl-acceptance/remake/<scene>.check` (last line `CHECK1895C <scene>: all four clips
equal ...` or `N of 4 clips DIFFER or are missing`), small records in `remake/clips/`, job logs in `remake/jobs/`.
The next scene is sent only when all hashes are equal; else `remake/STOPPED`. The frozen `clips/` and `jobs/` are never
written (never run fetch1895.sh). `probe1895.sh` wakes when the chain ends unless `remake/CHAIN-SEEN` is there:
touch it once the result is read.

**Rows rig, new home.** `author/calib1895c.sh` and `author/final1895c.sh` are the `a` scripts with the lane
(`/mnt/raid/smarton/fasth3-c21u08`), the rows box (yyz2-c21u08) and the host check changed, nothing else (the `a`
scripts keep their STOP line). The lane's venv has the same python 3.10.12, numpy 1.26.4, PyAV 17.1.0 and libav
versions as the frozen calibration's `dependencies`. `author/stage1895cal.sh [proof]` stages the two pinned tools
(acc1895author.py bd952714..., acc1895v2.py 7388edfc...), the six frozen pair records (`rows-v2`), R of ex4-s45 (copied
in the box from `/mnt/raid/smarton/fasth3-t1895/ref-ex4-s45`) and the frozen calibration records of ex4-s45 (so
`final` finds `author/ex4-s45/eps.json` on the box; it is the frozen one, not a re-run). With `proof`: one calibration
run of ex4-s45 against the dense clip made again, compared with the frozen calib1.json:
`t1895-author/rows/proof-c21u08/PROOF.txt` (`PROOF1895C equal` or `DIFFERS`).

**When a render ends** (ex4 s46 about 18:00 PST on yyz2-c21u08; the ex2 pair on yyz2-d26u08 03:00-10:00 PST 12-16;
the ex5 pair about 2 h after Quad's free note): `bash author/calib1895c.sh one <case> <render host>` (or
`watch "<case>:<host> ..."` detached with `--idle-ok`); it needs the scene's dense clip made again on the lane
(`out/t1895<scene>-served/frames/*-d5.yuv` and the mp4), so the chain must have passed that scene's hash check first.
After six: `bash author/final1895c.sh run`.

**yyz2-c31u02:** nothing starts before the coordinator passes on Quad's free note; then the two ex5 decodes on cores
6-31 only (see the 10:55 PST addendum for the commands).

## Addendum 11:20 PST 12-15 (run 7675, last): all 12 clips bit-equal, ex5 decodes started, watch and final step run by themselves

- **Cohort clips made again on yyz2-c21u08 (broker jobs ex4m, ex2m, ex5m, each rc 0, about 200 s):** `remake/ex4.check`,
  `ex2.check`, `ex5.check` each say all four clips equal to the frozen ones (lossless frames sha256 = frozen
  frames_sha256, mp4, sound, noise, latent). `note1895c.sh` sent the ROWS note to ltx-rt-mac (68152638d457d357) and set
  `remake/CHAIN-SEEN`. The lane's `out/t1895<scene>-served/frames/*.yuv` are what the calibration reads.
- **Rows rig on yyz2-c21u08 proved:** `author/stage1895cal.sh proof` gave `PROOF1895C equal`
  (`/home/smarton/fasth3/data/t1895-author/rows/proof-c21u08/PROOF.txt`): one calibration of ex4-s45 there equals the
  frozen calib1.json in every value (the four `path` leaves name the lane folder and are left out of the compare).
- **Free note for yyz2-c31u02 (Quad 9cd6e51f309d11f3, passed on 11:11 PST):** both ex5 decodes started 11:13 PST as
  `ref-ex5-s45c` (cores 6-17, 12 threads) and `ref-ex5-s46c` (cores 18-31, 14 threads), detach dir
  `/mnt/raid/smarton/fasth3-t1895/detach`, mirror in run 7675. Clips expected about 13:15 PST (to 13:30 PST). Quad's next
  window there: not before about 13:20 PST, with a heads-up and our yes first. Task 1917 runs on cores 0,3,32,35.
- **Runs by itself now (project host, detached in run 7675):** `calwatch` = `author/calib1895c.sh watch` over the five open
  cases (ex4-s46 on yyz2-c21u08, ex2 pair on yyz2-d26u08, ex5 pair on yyz2-c31u02): calibrates each case when its clip
  ends (only when `remake/<scene>.check` says all four equal: guard added in `one`), posts a note and an o937 line every
  2 h; at most 30 h. `finalwait` = `author/final1895c.sh wait`: once six `rows/<case>/eps.json` are here it freezes
  RULE-v2-author on the box and writes the six case records and `rows/final/FINAL.txt`; it posts nothing.
  `copy1895b` still copies each saved forward to `/home/smarton/fasth3/data/t1895-author/state/<case>/`.
- **Probe (`probe1895.sh <epoch>`):** wakes on a FAILED file; on the end of `finalwait`; on the end of `calwatch` when
  `finalwait` does not run; on a render job that ended or died while `calwatch` does not run; on a dead copy job; at the
  epoch. A render's end alone wakes nothing while the watch runs.
- **Notes sent this run:** plan c95995f52a5addbb, hash rows 68152638d457d357, times 3f0e658e5d2d00d8 (to ltx-rt-mac; the
  times note was 911 characters, 11 over our 900 limit: keep the next ones shorter and count before sending);
  2d7e86616e23bf3f to tt-buddy (our CPU renders on yyz2-d26u08 and yyz2-c31u02, a heads-up asked before a reboot).
- **Times:** ex5 pair about 13:15 PST 12-15; ex4 s46 forwards end about 18:04 PST, clip about 19:15 PST 12-15; ex2 s46
  forwards about 03:22 PST 12-16, clip about 05:30 PST; ex2 s45 slower in its first blocks (block 4 at 1340 s), between
  05:30 and 12:00 PST 12-16: read its run.log for a firmer time and send it.
- **Next wake (first after 12:40 PST):** (1) from `/home/smarton/tt-buddy-work`: `tt-project/harness/bin/box-claim --show`;
  where no other project holds the box, `box-claim yyz2-d26u08 FastH3 --what other --until <end of the ex2 pair, at most
  48 h> --note "<the renders>"` and the same for yyz2-c31u02 until the ex5 decodes end; release each when no FastH3 job
  computes there; never change another project's hold; a refusal is noted, not retried. (2) Read `calwatch.log`,
  `rows/*/eps.json`; send ltx-rt-mac a short `ROWS a-fl acceptance author, times:` note if a time moved. (3) When
  `finalwait` has ended: read `rows/final/FINAL.txt`, send the author rows (calibration, frozen author rule, six A-R
  case rows; no verdict) as notes under 900 characters each via `ttp note --reply 72d013482ae29cd5`, record the o937
  receipt with the sha256 lists, mark cells author-refs and note-ltx-rt-mac done. (4) A long render moved to yyz2-c31u02
  needs first a ROWS times note with its end time.
- Order o948 (ErosMax fast teeth, lips, knit) does not touch this task: nothing changed for it.

## State at 12:35 PST 12-15 (run 7684; this section wins over every earlier one)

What happened in this run (times PST 12-15):
- About 11:50: yyz2-d26u08 was power-cycled by its broker's own recovery (tt-buddy's note 30a75fd61b1ce106). Both ex2
  renders were lost in forward 1. FastH3's hold-list entry for the box is set until 17:54 PST 12-16
  (`box-claim yyz2-d26u08 FastH3 --what other ...`, run from `/home/smarton/tt-buddy-work`); the one for yyz2-c31u02 was
  set by the coordinator until 13:36. Ledger entry #10842 (blx04) covers `/home/smarton/fasth3/data/t1895-author`.
- Thread count binds a saved forward: ex5 s45 on yyz2-c31u02, started again with 12 threads, computed forward 1 again
  (its six forwards were made with 14 threads; the loop's input bits differ with the thread count). Stopped 12:02:45 by
  its own process group; its six forwards and `final-latents.pt` are intact on the box and on the project host
  (`state/ex5-s45/`, sha256 equal). It needs only its decode: `CPUS=6-17 THREADS=14 chain1895a.sh ex5 45` on
  yyz2-c31u02, AFTER the coordinator passes on Quad's end note (Quad's window on that box, end 15:10 at the latest).
  yyz2-c21u08 and yyz2-d26u08 have no free cores for it (30 of 32 run our renders, cores 1-2 carry the storage client,
  CPU n and n+32 are one core). Within 2 minutes of its start run.log must say `read back`, never `computed again`.
- The calibration watch runs as `calwatch2` of run 7684 (ex4-s46, ex2-s45, ex2-s46, ex5-s46; no ex5-s45 line, so a
  stopped render gives no false FAILED). When the ex5 s45 decode runs: a one-case watch
  `author/calib1895c.sh watch "ex5-s45:yyz2-c31u02"` (detached) and a line in the probe's render list.
- Order 6316 (owner's word, 12:04): option (a), a state save after every transformer block.
  - `author/ref1517.py` (copy of t1517's, sha256 e3c4f9ff...3182 at install) has `--block-state N`: after every N-th
    block of a forward it saves `{forward, key, index, h, sha256}` as `blockstate-f<forward>-b<blocks done>.pt` (temp
    name, fsync, rename, `.sha256` beside it; newest two kept; 1.67 GB, 5.5 s). At a forward's start the newest state of
    that forward whose key (sha of the forward's inputs) equals the loop's is loaded: blocks before it are skipped, the
    next one is the first computed; `RESUMED.txt` and a `resume` line in progress.jsonl name forward and block.
    `author/job1895a.sh` passes `--block-state ${BLOCK_STATE:-1}`.
  - Installed on yyz2-d26u08's rig only (`bin/*.pre6316` and `MANIFEST.sha256.pre6316` are the old ones). The rigs on
    yyz2-c31u02 and yyz2-c21u08 still have the old two files: install them the same way (scp to `.new`, backup,
    chmod --reference, mv, the two MANIFEST lines by temp file and mv) before the ex5 s45 decode and before any resume
    of ex4 s46. ex4 s46 is NOT restarted for it.
  - Both ex2 renders ended by their own process groups 12:13:20 and started again 12:13:24: `ref-ex2-s46w`
    (`CPUS=17-31 THREADS=15`) and `ref-ex2-s45w`, now `ref-ex2-s45x` (`CPUS=0,3-16 THREADS=15`), run 7684.
  - Proof of a faithful resume (ex2 s45, forward 1): block 2 computed straight (saved 12:23:34): tensor sha256
    a96835f732377e010b2a740a82036f19711f916ff668c79a3e867f0c389b8971, file sha256
    ea8854f73f3d0c58c67f1cb3bb62935d4223dd00195563fb95b20f09bb16b52d. Render stopped 12:23:43 (own process group
    230045), that file moved to `ref-ex2-s45/proof/`, started again 12:23:53; run.log 12:24:55 `forward 1: goes on after
    block 1 from blockstate-f1-b01.pt`; block 2 saved again 12:29:31 with the same tensor and file sha256; `cmp` of the
    two files: equal bytes. So ex2 s45 WAS RESUMED once: forward 1, after block 1 (manifest line owed, below).
  - Block time 272 s with the save. A forward (47 computed blocks) about 3.55 h; six about 21.3 h; decode about 2.2 h:
    both ex2 clips about 12:00 PST 12-16.
  - `author/blockcopy1895.sh` (job `blockcopy`, run 7684) brings the newest block state of each render in
    `blockcopy1895.list` to `state/<case>/` on the project host (hard link in the render's `hold/`, rsync, sha256 against
    the box, line in `BLOCK-SHA256`). The link gives 1.4 MB/s, so one state takes about 20 min and the host copy of a
    render is up to 1 h old: for a resume the state on the box comes first, the host copy only if the box is gone.
  - `author/blockwatch1895.sh` (job `blockwatch`, run 7684) writes `state/<case>/GONE` (box silent on 3 looks, no
    process and no DONE on 2 looks, or nothing new for 3 block times); `probe1895.sh` wakes on it. On such a wake: start
    the render again with the same CPUS and THREADS and a new job name (it resumes by itself), put the new job name in
    the probe's list. A box that does not come back: one note to tt-buddy and Quad, then the pair on the host cores of
    yyz2-c21u08 from the copied state (install the patched files there first; `ttp lock --cpu yyz2-c21u08` only to
    start, never wait on it over 5 minutes). No reset and no power action by us.
- Notes sent: yes to Quad e27531bdac6a7bff (answer 3a25638a2b0188fc: Quad starts after our ex5 s46 decode ends, ends
  by 15:10); ROWS note for order 6316 at 12:31; times to ltx-rt-mac 0096567107a9fac8; reply to tt-buddy
  10e3824ac4c4eaea.
- Commit 0458c4c46d24 has the scripts.

Next steps, in order:
1. ex5 s46 (yyz2-c31u02): pipeline call done 12:31:34, export running. At its DONE: check that the watch has its R on the
   rows rig and the project host has what is needed, send Quad the release line (`ttp note --reply 3a25638a2b0188fc`),
   `box-claim yyz2-c31u02 FastH3 --release`. Start nothing on that box until Quad's end note is passed on.
2. After Quad's end note: patched files onto yyz2-c31u02's rig, ex5 s45 decode, its watch, probe line, c31u02 hold entry.
3. Manifest: when the author rows are bound, the manifest names `ex2-s45: resumed once, forward 1, after block 1 (proof
   of order 6316; equal bytes)` and every later resume from `ref-<case>/RESUMED.txt`.
4. As before: calibration per case (the watch), `finalwait` freezes RULE-v2-author at six `eps.json`, rows notes to
   ltx-rt-mac under 900 characters via `--reply`, o937 receipt, release the d26u08 hold entry when the pair has ended.

## State at 12:45 PST 12-15 (run 7684, later part; this section wins over the next steps of the 12:35 section)

- ex5 s46 ended 12:33 PST on yyz2-c31u02 (chain rc 0, DONE 12:32:58, 243 frames, authors-export.mp4). The watch
  (calwatch2) logged its end at 12:35:58 and copies R to the rows rig on yyz2-c21u08, then starts its calibration
  box run there. My own copy of its outputs to the project host: job `pull-ex5-s46` of run 7684
  (`/home/smarton/fasth3/data/t1895-author/state/ex5-s46/out/`, then `LOCAL.sha256`).
- yyz2-c31u02 handed back at 12:41 PST: release line to Quad filed as 073187d6b002fa30 (reply to 3a25638a2b0188fc;
  it says the two result copies end by about 12:50 PST), `box-claim yyz2-c31u02 FastH3 --release` done (the list shows
  the box free). NOTHING of ours starts or connects there until the coordinator passes on Quad's end note (Quad:
  by 15:10 PST at the latest). For that: the wake probe has no ex5 line any more (7dc23bed1299), and the two ex5 lines
  of `author/copy1895a.list` are commented out (1b62a56b0fc6; the per-forward copy job reads the list each round).
  The patched ref1517.py and job1895a.sh are already on that box's rig (12:35 PST, manifest check passes).
- Manifest: `tt-project/t1895/author/MANIFEST-ADDITIONS.json` (3f32173c3ec4) holds what the next bound manifest takes
  over: the render tool's hashes before and from order 6316 and which render ran with which, the one resume so far
  (ex2-s45, forward 1, after block 1, 12:24:55 PST, the proof) and the proof's hashes. Every later resume goes into
  its `resumes` list from `ref-<case>/RESUMED.txt` before the manifest is bound.
- Order 6316 (o949): receipt recorded 12:42 PST with the proof hashes and the commits.
- Block copy to the project host: one state (1.67 GB) takes about 23 min, one at a time over both renders, so the
  host copy of a render is 45-70 min behind; the on-box state is the first source for a resume.
- o937 progress lines: the watch records one about every 2 h by itself (calib1895c.sh watch, every 6600 s) while it
  has open cases (until 18:03 PST 12-16 at the latest); the next is due about 13:53 PST.

Next steps, in order:
1. After the coordinator has passed on Quad's end note (never before): on yyz2-c31u02
   `box-claim yyz2-c31u02 FastH3 --what other --until <+4 h> --note "<decode of one author clip, cores 6-19>"` (from
   /home/smarton/tt-buddy-work), then
   `ttp detach --remote yyz2-c31u02 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex5-s45d -- env CPUS=6-19 THREADS=14 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex5 45`
   (14 threads is what binds: its six forwards were computed with 14; the core list may be any 14 of 6-31). Within
   2 minutes of the loop's start `ref-ex5-s45/run.log` must say `read back` for each forward and never `computed
   again` (if it does: stop it by its own process group and find out why). Then a one-case watch
   `ttp detach calwatch-ex5s45 --idle-ok "waits on a CPU render" -- bash tt-project/t1895/author/calib1895c.sh watch "ex5-s45:yyz2-c31u02"`,
   the line `yyz2-c31u02 <run> ref-ex5-s45d ex5-s45` in the probe's list, the ex5-s45 line of copy1895a.list back,
   and at its end the hold entry released. Decode + export took 78 min on ex5 s46.
2. A GONE wake: restart that render with the same CPUS and THREADS under a new job name; add the resume to
   MANIFEST-ADDITIONS.json from RESUMED.txt.
3. As before: calibration per case (the watch), `finalwait` (run 7675) freezes RULE-v2-author at six `eps.json`, rows
   notes to ltx-rt-mac under 900 characters via `--reply`, o937 receipt, release the d26u08 hold entry when the pair
   has ended (entry runs to 17:54 PST 12-16).
- 12:50 PST: both copies of ex5 s46 have ended. Project host: 243 frames, LOCAL.sha256, all 245 rows of the box's
  R.sha256 equal (job pull-ex5-s46 rc 0 at 12:49). Rows rig on yyz2-c21u08: 243 frames, COPIED; the watch started the
  calibration box run of ex5-s46 at 12:50. From then on no process of this task is on yyz2-c31u02.

## State at 13:05 PST 12-15 (run 7691; adds to the 12:45 PST section, which still holds)

- Read 12:58 PST: ex2 s45 at block 9 and ex2 s46 at block 10 of 50 of forward 1 on yyz2-d26u08 (238 s a block now,
  host load 35); ex4 s46 on yyz2-c21u08 in forward 4 at block 40 of 50 (149 s a block, CPUs 0,3-31, load 31.6; loop end
  about 17:30, clip about 19:00-19:15). ex5 s46: eps.json on the project host since 12:52 (three runs identical).
  All helper jobs alive (blockwatch, blockcopy, calwatch2 of run 7684; finalwait, copy1895b of run 7675).
- ROWS note of 13:00 PST (coordinator's update of 12:55, item 2): ex5 s46 whole on the project host, release line
  and hold-list release 12:41, times unchanged; ex5 s45 fallback time about 21:00.
- Block copy rate (update of 12:55, item 4): the script sets no limit. `ttp copy` puts the shared copy lane's cap on it
  (`ttp config FastH3 copy`: rate_kbps 2000, for every project's copies over the bridge) and the link is shared with
  another project's bulk copy; measured 1.19 MB/s. It is the route's own: left as is.
- Neither yyz2-c21u08 nor yyz2-d26u08 has a whole free core (c21u08: our render on 0,3-31, the storage client on 1-2;
  d26u08: 30 threads of ours). So the ex5 s45 decode waits for Quad's end note (passed on by the coordinator).
- Hand-off: waiting on `probe1895.sh 1797377400` (the epoch is 15:30 PST 12-15).

Next steps, in order:
1. A wake with Quad's end note in the spec: step 1 of the 12:45 PST section (hold entry, decode on yyz2-c31u02 with
   THREADS=14, `read back` check, one-case watch, probe line, copy list line).
2. A wake at 15:30 PST with no end note (update of 12:55, item 3): one ROWS note (under 900 characters) that the decode
   goes to yyz2-c21u08 after ex4 s46 ends (about 19:15, so the clip about 21:00). State for it on the project host:
   `state/ex5-s45/` (six forwards of 57 MB and final-latents.pt, 373 MB in all; sha256 equal to the box's). The folder
   `ref-ex5-s45` on yyz2-c21u08 does not exist yet: `ttp copy rsync` the state into
   `/mnt/raid/smarton/fasth3-t1895/ref-ex5-s45/` there (33 G free on /mnt/raid at 12:58), then once ex4 s46 has its
   DONE: `ttp lock --cpu yyz2-c21u08 -- ttp detach --remote yyz2-c21u08 --dir /mnt/raid/smarton/fasth3-t1895/detach ref-ex5-s45e -- env CPUS=3-16 THREADS=14 bash /mnt/raid/smarton/fasth3-t1895/bin/chain1895a.sh ex5 45`
   (install the patched ref1517.py and job1895a.sh on that rig first, as the 12:35 PST section says). Risk: the text
   state and noise are made again on that box; if run.log says `computed again` for forward 1, stop it by its own
   process group (the saved forwards do not bind there) and wait for yyz2-c31u02 instead. Never two copies of the decode:
   if Quad's end note comes first, the decode runs on yyz2-c31u02 and nothing starts on yyz2-c21u08.
3. As in the 12:45 PST section: GONE wakes, calibration per case, finalwait, rows notes, o937 receipt, hold entries.

## State at 15:55 PST 12-15 (run 7711; order 6367: a box per render; this section wins over the earlier ones where they differ)

Done this run (times PST):
- ex5 s45 decode started 15:17:52 on yyz2-c31u02 (job `ref-ex5-s45d`, run 7711, CPUs 6-19, 14 threads; expected end about
  16:40, conservative 16:55). Its calibration watch: local job `calwatch-ex5s45` (run 7711). Box list entry of FastH3 on
  yyz2-c31u02 made (until 17:17; extend it for the ex2 s45 render).
- `ref1517.py --loop-threads` and `job1895a.sh LOOP_THREADS` (commit 76db824ee05d; installed on yyz2-d26u08 and
  yyz2-c31u02 with `author/install6367.sh`, MANIFEST lines rewritten; not on yyz2-c21u08): the thread count changes at
  the loop's first input, so saved forwards made with 15 threads are still read back. Proven on ex2 s46: ended by its
  own process group after the save of block 45 of forward 1 (15:35:53), on again 82 s later with 30 loop threads on
  CPUs 17-31,49-63 (job `ref-ex2-s46x`, run 7711, python pid 3019785): run.log lines 137-138. Block 46 took 251 s
  (325 s before, with 15 threads). LOOP_THREADS is chosen once per render; later CPU changes only by `taskset -a -cp`.
- `author/stopatsave.sh FOLDER [now]` (on both boxes in `$T/bin`, sha256 d5cbae909c90...): ends a render of ours by its
  own process group right after its next save.
- `author/move6367.sh` (local job `move6367`, run 7711, started 15:46; log `state/runs/7711/move6367.log`): waits for
  ex2 s45's `forward00.pt` on yyz2-d26u08 (about 16:08), copies it here and to yyz2-c31u02 (sha256 equal), ends the
  source after its next save, starts `ref-ex2-s45y` on yyz2-c31u02 (CPUS 0,3,20-31,32,35,52-63; 15 threads, then 28),
  checks `forward 1: read back from forward00.pt`, re-pins ex2 s46 to 0,3-31, puts `author/blockcopy1895.list` on the
  new box and writes `state/ex2-s45/MOVED`. Its STOP lines say what to do when a step fails (rc 3/4: nothing changed;
  5: back on yyz2-d26u08 as `ref-ex2-s45z`; 6: runs nowhere, start by hand on one box only).
- `author/rewatch6367.sh HOST SCENE SEED CPUS_ALONE CPUS_SHARED LOOP` (not started yet): starts a render again after a
  host restart. Start it only after MOVED exists:
  `ttp detach rewatch-ex2s45 --idle-ok "waits on a CPU render" -- bash tt-project/t1895/author/rewatch6367.sh yyz2-c31u02 ex2 45 0,3,6-31 0,3,20-31,32,35,52-63 28`
  and for ex2 s46: `... rewatch6367.sh yyz2-d26u08 ex2 46 0,3-31 0,3-31 30`.
- The 7 processes of ours seen on yyz2-d26u08 are pytest workers of push checks spilled to that host (nice 19), not
  scoring; not this task's, not touched. Owed to the coordinator in the next ROWS note.

Next steps, in this order:
1. Read `move6367.log` until `MOVED written` (about 16:17).
2. Within 40 min of the source's end: `ttp detach --stop` calwatch2 (run 7684) and start `calwatch3`:
   `ttp detach calwatch3 --idle-ok "waits on a CPU render" -- bash tt-project/t1895/author/calib1895c.sh watch "ex4-s46:yyz2-c21u08 ex2-s45:yyz2-c31u02 ex2-s46:yyz2-d26u08"`;
   put the new job's rc in `probe1895.sh` in place of `7684/calwatch2.rc`. calwatch2 would write `rows/ex2-s45/FAILED`
   after 8 looks without the render on yyz2-d26u08.
3. Start the two rewatch jobs; name them in the probe (a dead waiter wakes) and here.
4. After the ex5 s45 decode ends: check its copy here and its calibration rows; re-pin ex2 s45 on yyz2-c31u02 to
   0,3,6-31 (`taskset -a -cp`, our own pid); ROWS note (decode end; the moves with block times before and after; the
   7 processes); one line to tt-buddy (`ttp note --reply 3970f5017938a2c3`); if the decode will not be done by 17:15,
   a ROWS note with its real end before 16:45.
5. Probe list lines for the new jobs, `author/copy1895a.list`, `author/MANIFEST-ADDITIONS.json` (s46 restart at block
   45, state tensor sha256 c0a79d9d6452..., threads 15 -> 30; the s45 move with forward00.pt's sha256, 15 -> 28).
6. Box list: extend FastH3's entry on yyz2-c31u02 to the ex2 s45 render's end + 30 min.
7. o937 progress line; hand-off `waiting` on `tt-project/t1895/probe1895.sh <epoch>`.
Times promised (notes of 15:25): ex5 s45 about 16:40; ex4 s46 about 18:30; both ex2 clips 04:00-05:30 12-16; the freeze
and the A-R rows about 1 h after the last clip.

## State at 16:08 PST 12-15 (run 7711): the urgent update of 15:55 PST wins over the plan above

Coordinator's decision after ltx-rt-mac's note facac4c1c6baf89c: the ex2 pair keeps its 15-thread recipe unless a
block computed with 15 and with 30 threads is equal byte for byte. What is done:
- `move6367` stopped at 15:51:49 PST before it changed anything (ex2 s45 still on yyz2-d26u08, 15 threads, job
  ref-ex2-s45x, CPUs 0,3-16).
- ex2 s46 (yyz2-d26u08, job ref-ex2-s46x, CPUs 17-31,49-63) has run with 30 loop threads since block 46 of forward 1
  (15:37:15 PST). Its last 15-thread state is kept on the box: `$T/keep6367/ex2-s46/blockstate-f1-b45.pt`
  (file sha256 7068d2d6..., tensor sha256 c0a79d9d...).
- Test (job `test6367` of run 7711, driver `author/test6367.sh`, box side `author/blocktest6367.sh`, all on
  yyz2-c31u02 CPUs 0,3,20-31 + siblings): from ex2 s46's forward00.pt block 1 of forward 2 with 15 threads (arm t15)
  and with 30 (arm t30); from ex2 s45's forward00.pt the same block with 15 threads. Lines go to
  `/home/smarton/fasth3/data/t1895-author/test6367/RESULTS` (STATE, OK/FAIL, OWN), `DONE` at the end.
  Read: (a) = s46 t15 tensor sha256 against s46 t30; t30 against OWN ex2-s46 = host equality at 30 threads;
  (c) = s45 t15 against OWN ex2-s45 (yyz2-d26u08's own 15-thread block).
- Next by result: (a) equal -> s46 goes on as it is, proof to ltx-rt-mac. (a) differ -> `author/back6367.sh`
  (detached; s46 back to block 45 of forward 1 with CPUS=17-31, 15 threads throughout, job ref-ex2-s46r; the 30-thread
  files to ref-ex2-s46/aside-30threads/). (c) equal -> `LOOP_B=0 CPUS_B=<15 real cores> move6367.sh`, then within
  40 min `after6367.sh` with its thread arguments set to 0 (calwatch2 writes FAILED for a render that left its host).
  (c) differ -> s45 stays, nothing moves.
- Owed: reply to ltx-rt-mac (`ttp note --reply facac4c1c6baf89c`) with a, b, c and the sha256 values; ROWS note with
  the new times and that the 7 processes on yyz2-d26u08 are spilled push-check pytest workers (not scoring); the
  records of point d in `author/MANIFEST-ADDITIONS.json` (its line "ex2-s45 from forward 2 (after its move...)" is
  not true yet); the stale s46 line of probe1895.sh; ex5 s45 decode's end (about 16:40 PST): tt-buddy line
  (`--reply 3970f5017938a2c3`), box-list entry on yyz2-c31u02.

## State at 16:32 PST 12-15 (run 7711): first test result, route down, waiting

- Route to yyz2-c31u02, yyz2-d26u08 and yyz2-c21u08 is down since about 16:15 PST ("loopback forward refused";
  outage list: Mac bridge route down since 16:19 PST, owner ttproject). Not ours to fix: no tunnel, no retry loop.
  The renders, the decode and the test arm on the boxes go on by themselves; watchers and the driver wait.
- `state/ex2-s46/GONE` (16:20 PST) is blockwatch's "the box gave no answer on 3 looks": NOT a dead render. Start
  nothing before the box has been read (never two copies).
- Test (a), first arm: block 1 of forward 2 of ex2 s46 from forward00.pt (sha256 150270e4..): 15 threads on
  yyz2-c31u02 tensor sha256 3adda3ab..; the render's own block with 30 threads on yyz2-d26u08 7bfa6b48..: differ.
  The 30-thread arm on yyz2-c31u02 (`$T/test6367/ex2-s46-t30/RESULT`, started 16:14:30 PST) is unread; driver
  `test6367b` (run 7711) polls for it until about 17:04 PST, then goes on to OWN 46, STATE/arm/OWN of s45.
- Sent 16:29 PST: ROWS note (decode end expected 16:40, at the latest 16:55 PST, unconfirmed; hold the 17:15 PST
  install on yyz2-c31u02 until ref-ex5-s45/DONE is seen; first test result; times; the 7 processes on yyz2-d26u08 are
  push-check workers).
- Exact next step, once `tt-project/t1895/probe6367.sh <epoch>` passes (route back and a t30 line in
  `/home/smarton/fasth3/data/t1895-author/test6367/RESULTS`):
  1. `grep -E '^(OK|FAIL|OWN)' RESULTS`. A FAIL line from the outage: read the RESULT on the box, or start the
     driver again under a new name (`ttp detach test6367c --idle-ok "waits on test blocks on yyz2-c31u02" --step none
     -- bash tt-project/t1895/author/test6367.sh`; an existing RESULT is reused).
  2. t30 on c31u02 = t15 (3adda3ab..): threads do not change the numbers (a): s46 goes on as it is; the host does,
     so (c) is expected to differ and s45 stays on yyz2-d26u08. t30 != t15: (b) `ttp detach back6367 --idle-ok "waits
     on a block save on yyz2-d26u08" --step none -- bash tt-project/t1895/author/back6367.sh`, then the s46 line of
     probe1895.sh -> `yyz2-d26u08 7711 ref-ex2-s46r ex2-s46`.
  3. (c) s45 t15 on c31u02 against OWN ex2-s45: equal -> `LOOP_B=0 CPUS_B=<15 real cores> move6367.sh`, then within
     40 min after6367.sh; differ -> nothing moves.
  4. `python3 tt-project/t1895/author/records6367.py`, tp-commit it with MANIFEST-ADDITIONS.json.
  5. Reply to ltx-rt-mac (`ttp note --reply facac4c1c6baf89c`, a few lines, a/b/c with the sha256 proofs,
     `[Authored by AI]`), then a ROWS note (under 900 characters) with the new times.
  6. ex5 s45 decode: check DONE on the box and the copy here (`calwatch-ex5s45`), one line to tt-buddy
     (`ttp note --reply 3970f5017938a2c3`), release or extend FastH3's entry for yyz2-c31u02 in the box list.
  7. o937: progress at least every 2 h (last 16:3x PST); receipt when the six clips, the freeze and the A-R rows exist.
- Times as measured: ex4 s46 (yyz2-c21u08) forward 6 block 24/50 at 16:07 PST -> clip about 18:00-19:00 PST. ex2 pair
  at 15 threads sharing yyz2-d26u08, 300-340 s a block, 250 blocks left each (s46: 255 after a way back): forward 6
  ends about 13:00-15:30 PST 12-16, clips 14:30-17:00 PST 12-16: past the yyz2-d26u08 install of 14:00 PST 12-16
  (said in the ROWS note of 16:29 PST). A box of its own (about 200 s a block) would give about 08:00 PST 12-16.

## State at 16:45 PST 12-15 (run 7711): tests read, ex2 s46 back at 15 threads, move of ex2 s45 under way

- Route to the three yyz2 boxes back since 16:26 PST (the ROWS note and o937 line of that time carry clock times a few
  minutes ahead: they went out about 16:25-16:26 PST).
- Test (a), ex2 s46, block 1 of forward 2 from forward00.pt sha256 150270e4..f7b1, on yyz2-c31u02: 15 threads tensor
  sha256 3adda3ab..8d51, 30 threads 7bfa6b48..e559 = the 30-thread render's own block on yyz2-d26u08. The thread count
  changes the bits; the two hosts give equal bytes at 30 threads.
- (b) done 16:33:19 PST: ex2 s46 back at block 45 of forward 1 (tensor sha256 c0a79d9d..cacb, file 7068d2d6..5162), job
  `ref-ex2-s46r` on yyz2-d26u08, CPUs 17-31, 15 threads throughout. The 30-thread products (forward 1 blocks 46-50 ->
  forward00.pt 150270e4.., forward 2 blocks 1-10) lie in `aside-30threads/` on the box and on the project host
  (state/ex2-s46/aside-30threads/, README), unused.
- (c) read 16:39 PST: ex2 s45, block 1 of forward 2 from forward00.pt sha256 3d6e9dc6..734b at 15 threads on
  yyz2-c31u02: tensor sha256 e8ac62e7f8ddc768ac6f8c24a8d5e5a7fdd90d16ce4191e5e584f987813b07b5 = the render's own block
  on yyz2-d26u08 (file 088fc65b..aed8). Equal: the move is allowed. Records: key `order_6367_records` of
  author/MANIFEST-ADDITIONS.json (commit e28a8e8ed2c9).
- ex5 s45: decode ended 16:36:23 PST (DONE on yyz2-c31u02); tt-buddy told on its thread (note 00d9a8c82930f7dd);
  the copy and calibration here run as job `calwatch-ex5s45` (run 7711).
- Order 6401 (16:36 PST update): move ex2 s45 to yyz2-c31u02 on cores 6-20, 15 threads (task 1940 has cores 21-31 and
  0-3 there, the checks stage 4-5 and 36-41). Mover started 16:40:55 PST as job `move6367b` (run 7711,
  `CPUS_B=6-20 LOOP_B=0 NAME=ref-ex2-s45y`); it moves the forward-1 state (57 MB, on three hosts) and the render does
  forward 2 again from block 1 there (a block state is 1.67 GB, 46 min over two hops: slower than redoing 7 blocks).
- After `state/ex2-s45/MOVED` exists: within 40 min `bash tt-project/t1895/author/after6367.sh` from the project root
  (stops calwatch2, which would else write rows/ex2-s45/FAILED; starts calwatch3 and the restart waiters
  rewatch-ex2s45 on cores 6-20 and rewatch-ex2s46 on 17-31; edits the probe: tp-commit it). Then read each waiter's
  first look in its log: it must say the render is alive (LOOK-alive), never start a second copy.
- Seen in ex2 s45's run.log: block 7 of forward 2 saved 6 s after block 6 with the same tensor sha256 (d5597a67..):
  the state did not change in that block. Not looked into; compare with ex2 s46's forward 2 when it gets there.
- Times as of now: ex4 s46 forward 6 block 36/50 at 16:36:55 PST (151 s a block): forward ends about 17:12 PST, clip
  about 18:35 PST. ex2 s45 on yyz2-c31u02: about 08:00 PST 12-16, at the latest 11:00 PST. ex2 s46 alone on
  yyz2-d26u08: about 09:30 PST 12-16, at the latest 13:00 PST. Freeze and A-R rows about 2 h after the last clip.

## State at 16:50 PST 12-15 (run 7711, hand-off): ex2 s45 moved, watchers swapped

- ex2 s45 moved: source on yyz2-d26u08 ended 16:44:51 PST after the save of blockstate-f2-b08; job `ref-ex2-s45y` on
  yyz2-c31u02 (remote detach, mirror in run 7711), CPUs 6-20, 15 threads throughout, read forward00.pt back at
  16:46:11 PST and does forward 2 from block 1. `state/ex2-s45/MOVED` written. ex2 s46's affinity on yyz2-d26u08 is
  now 0,3-31 (15 threads as before).
- `after6367.sh` ran at 16:47 PST: calwatch2 (run 7684) stopped; `calwatch3` (run 7711) launched but WAITS on blx04's
  stream hold (launched without `--step none`): it starts by itself when the stream ends. Next wake: check
  `tail -2 tt-project/state/runs/7711/calwatch3.log`; if it still waits when a clip is DONE, start the same command
  under a new name with `--step none` only if calib1895c.sh computes off blx04 (read its header first), and point the
  probe at the new name.
- The probe edit in after6367.sh failed (its assert on the old list lines): edited by hand (commit f877557e30a6):
  calwatch3 of run 7711, line `yyz2-c31u02 7711 ref-ex2-s45y ex2-s45`. The waiters' block is NOT in the probe.
- Restart waiters: the two launched by after6367.sh waited on the stream hold and were stopped; running instead
  (run 7711, `--step none`): `rewatchb-ex2s45` (yyz2-c31u02, cores 6-20) and `rewatchb-ex2s46` (yyz2-d26u08, cores
  17-31). First looks 16:47 PST: `LOOK 3 0` on both (render, chain and job alive, no other render of ours).
  rewatch6367.sh has not yet been seen doing a restart: after a host restart read `state/<case>/RESTARTS` and the
  waiter's log, and check that one render runs.
- Sent: ltx-rt-mac 164dd91c1de03aec (a, b, c with hashes); tt-buddy 00d9a8c82930f7dd (decode end) and a second line
  (both installs may go ahead); ROWS note 16:48 PST; o937 progress 16:44 PST (next by 18:44 PST).
- Box list: yyz2-c31u02 FastH3 until 11:44 PST 12-16 (ex2 s45); yyz2-d26u08 until 17:54 PST 12-16.
- Next step: wake by `tt-project/t1895/probe1895.sh 1797387600` (18:20 PST): read ex4 s46 (clip about 18:35 PST) and
  the ex5 s45 calibration (`calwatch-ex5s45`), send their ROWS notes, o937 progress, measure the block rate of each
  ex2 render alone on its box and correct the times.

## State at 18:35 PST 12-15 (run 7734, hand-off waiting)

Run 7734 acted on the updates of 16:55, 17:25 and 18:20 PST 12-15.

- /tmp: the three flagged files and the other task files found there are in the task folder
  (`author/order6367/`, `drafts/`, `drafts/h-12-14/`), commit 427bb97f4117. Nothing of the task is left in /tmp.
- ex4 s46: the render job included the decode. Clip done 18:04 PST on yyz2-c21u08 (243 frames, export sha256
  fd62775af69308aa); calwatch3 calibrated it by 18:06 PST (rows/ex4-s46/eps.json, three runs identical) and posted the
  note and the o937 line itself. No decode had to be started. **4 of 6 clips done** (ex4 s45, ex4 s46, ex5 s45, ex5 s46).
- Live renders (BLOCK-LOOK at hand-off: s45 `1797388337 1 1 132 run.log blockstate-f2-b28.pt`; s46 `1797388337 1 1 23 run.log blockstate-f2-b28.pt`):
  - ex2 s45 on yyz2-c31u02, cores 6-20, 15 threads, remote job ref-ex2-s45y of run 7711. 243 s a computed block
    before 18:00 PST, 267 s after (+10 %, load 27.7). Clip about 10:45 PST 12-16, at the latest 13:00 PST.
  - ex2 s46 on yyz2-d26u08, cores 0,3-31, 15 threads, remote job ref-ex2-s46r of run 7711. 221 s before, 232 s after
    (+5 %, load 19.7). Clip about 09:30 PST 12-16, at the latest 13:00 PST.
  - Flash drops blocks 7, 22 and 23 of 50 (they repeat the hash of the block before in every forward of both
    renders): 47 computed blocks a forward. Not a fault.
- After the move of ex2 s45 (16:45 PST): blocks 1-8 of forward 2 computed on yyz2-c31u02 equal the blocks saved on
  yyz2-d26u08 before the move, 8 of 8 tensor sha256 (`author/order6367/ex2-s45-forward2-blocks-1-8-two-hosts.txt`).
  The first box's run.log and progress.jsonl up to the move are kept in
  `state/ex2-s45/d26u08-until-move.*` on the project host (hashes equal to the box).
- `author/copy1895a.list` still named yyz2-d26u08 for ex2 s45: fixed to yyz2-c31u02 (copy1895b reads it each pass).
- Hold list of tt-buddy: FastH3's entry on yyz2-c31u02 now runs until 14:00 PST 12-16 (task 1895 cores 6-20,
  task 1940 cores 0-3,21-31); the yyz2-d26u08 entry until 17:54 PST 12-16 is unchanged.
- New watcher `rate1895` (run 7734, `author/rate1895.sh`, list `author/rate1895.list`): every 20 min the seconds a
  computed block of each render (last 20 block lines of run.log, newest forward only) against 243 s / 221 s; over
  115 % on two looks in a row: one ROWS note with both block times and the box's 1-minute load, once a case
  (`state/CASE/RATE.log`, `RATE-OVER`, `RATE-NOTED`). First look 18:31 PST: 251 s and 228 s (+3 % each; the window
  spans 18:00). Stop file: `state/rate.stop`.
- Watchers alive at 18:30 PST: blockwatch, blockcopy (run 7684); calwatch3, rewatchb-ex2s45, rewatchb-ex2s46
  (run 7711); finalwait, copy1895b (run 7675); rate1895 (run 7734). No RESTARTS file exists: no restart so far.
  blockwatch and the restart waiters test the render's process (pid, command line) and its newest block state.
- `probe1895.sh` rewritten (commits cf60d9cfbfc9, 6db6f0a40ab4): names only the two ex2 renders; wakes on FAILED,
  GONE, a RESTARTS line not yet in RESTARTS.seen, a restart waiter that ended before rewatch.done, a BLOCK-LOOK over
  30 min old without rewatch.done, a dead watcher, calwatch3 ended without the final step, finalwait ended, the epoch.
- Notes sent 18:30-18:35 PST: ROWS note (4 of 6, times, block times against the 15 % line); reply to ltx-rt-mac
  (df4e86d26fb4ebe1, on facac4c1c6baf89c); reply to tt-buddy (743c110467036432, on 3970f5017938a2c3); o937 progress
  18:30 PST. calwatch3 records the o937 line about every 110 min and posts each clip's note when it ends.
  Drafts in `drafts/run7734/`.

Next step (the wake): if the probe says a restart happened: read `state/CASE/RESTARTS`, check that exactly one
render runs on the box, write the restart into `author/order6367/` (time, box up-since, the block state it resumed
from with its sha256), tell ltx-rt-mac via `--reply`, then `cp RESTARTS RESTARTS.seen`. If the final step has ended:
read `rows/final/FINAL.txt` and `finalwait.log` of run 7675, send the A-R rows (rule RULE-v2-author as frozen, no
verdict of ours) to ltx-rt-mac under 900 characters a note via `--reply`, ROWS note, o937 receipt, release the
hold-list entries on yyz2-d26u08 and yyz2-c31u02 (task 1940 still uses c31u02: only our part of the note).

## State at 20:50 PST 12-15 (run 7756, hand-off waiting; adds to the 18:35 PST section, which still holds)

Woken by the 20:35 PST update (data: Quad's tray smoke on yyz2-c31u02 20:35-21:40 PST through tt-buddy's broker; the
broker's recovery may power-cycle the box) and the 20:40 PST update (order of message id 6434, task #1942: does not
touch this task). Nothing restarted, nothing changed on a box.

- Both ex2 renders run, forward 3 of 6, no RESTARTS file. BLOCK-LOOK 20:39 PST: s45 blockstate-f3-b08, s46 f3-b09.
  Forward 2 took 12137 s (s45; 269-272 s a block, +11-12 %) and 11329 s (s46; up to 254 s, +15 %, never over the
  line on two looks: no RATE-OVER, no flag asked). Forward 3 so far: 242 s (s45) and 236 s (s46) a computed block.
- Times: ex2 s46 clip about 10:00 PST 12-16 (was 09:30), ex2 s45 about 10:45 PST; latest 13:00 PST for both; freeze
  and A-R rows about 13:00 PST, latest 15:00 PST. Decode after forward 6 is part of the render job (about 70 min).
- Watchers alive (probe says not yet at 20:40 PST): blockwatch, blockcopy (run 7684); calwatch3, rewatchb-ex2s45,
  rewatchb-ex2s46 (run 7711); finalwait, copy1895b (run 7675); rate1895 (run 7734). rewatch6367.sh read again:
  two looks without a render, then chain1895a.sh from the newest block state, 15 threads, a line in RESTARTS; the
  probe wakes on GONE of the old remote job and on a new RESTARTS line.
- Sent 20:45 PST: update ack, ROWS times note, o937 progress. No note to another project this run.
- Wake: `tt-project/t1895/probe1895.sh 1797453000` (12:30 PST 12-16, ahead of the 13:00 PST line agreed with tt-buddy
  for yyz2-d26u08). Next step as in the 18:35 PST section. After a restart on yyz2-c31u02 also put the new remote
  job name (ref-ex2-s45-rN) into the probe's list in place of ref-ex2-s45y.

## State at 00:10 PST 12-16 (run 7796, hand-off waiting)

Run 7796 acted on the update of 22:43 PST and the orders of 23:55 and 23:58 PST 12-15.

- ex2 s45: yyz2-c31u02 was restarted (up since 23:50:44 PST 12-15, tt-buddy's broker recovery). The waiter
  rewatchb-ex2s45 (run 7711, still running) started the render again by itself at 23:54:53 PST as remote job
  **ref-ex2-s45-r1** (python pid 23980, nice 19, cores 6-20, 15 threads, one copy). Forwards 1-3 read back from
  forward00-02.pt; forward 4 goes on after block 7 from blockstate-f4-b07.pt (tensor sha256 7172bcfb...1998, file
  sha256 92d72060...ad3a); block 8 computed again; about 13 min lost. After the restart: blocks 8, 9, 10 took 221, 204,
  210 s (244-251 s before; load 15-21). At 00:06:36 PST: block 10 of forward 4, 160 of 300 blocks (150 of 282 computed).
  Record: `author/order6367/ex2-s45-restart-1.txt`; ltx-rt-mac told (note 75dfa71cc45d567c, a reply to
  facac4c1c6baf89c); `RESTARTS.seen` = `RESTARTS` (1 line).
- Nothing else of ours was lost on yyz2-c31u02: forward00-02.pt, blockstate-f4-b06/b07.pt, RESUMED.txt and hold/ are
  there. Project host: forward00-02.pt whole, blockstate-f3-b41/b48.pt whole; the copy of blockstate-f4-b07.pt was cut
  (125 MB of 1671 MB); blockcopy (run 7684) runs its rsync from yyz2-c31u02 again since 00:06 PST.
- ex2 s46 on yyz2-d26u08 (job ref-ex2-s46r, pid 200114, cores 0,3-31): block 12 of forward 4 at 00:05:11 PST, 162 of
  300 (152 of 282 computed). Forward 3 took 197.51 min (252 s a block); forward 4 so far 206-277 s, mean 226 s; load 26.
  No FastH3 process other than the render loads the box: the other load is tt-project's check suite spilled there
  (pytest -n 8 and `ttp checks`, nice 19, CPUs 48-63 = the sibling threads of cores 16-31) and root's wekanode
  (2 x 99.9 %). Nothing of ours to nice or move; nothing touched.
- Times (estimates, in the note of 00:08 PST): s45 clip 08:45-10:40 PST 12-16 (132 blocks at 212-251 s, decode
  50-80 min: measured 48.8 and 77.1 min on ex4 s46 and ex5 s46); s46 clip 09:05-11:05 PST (130 blocks at 226-268 s),
  up to 1 h 55 min earlier than the 11:00-12:50 PST told in the chat. Latest 13:00 PST stands for both.
- The probe is new (commit 583b21820dc6): `tt-project/t1895/probe1895.sh 1797454800` passes only on (a) a clip:
  `rows/CASE/eps.json` on the project host (or `state/CASE/rewatch.done` over 45 min old without it), (b) a restart:
  RESTARTS longer than RESTARTS.seen, a waiter ended without the clip, or the current remote job (ref-CASE-rN, N =
  lines of RESTARTS; before a restart ref-ex2-s46r) gone for over 15 min with no new start, (c) 13:00 PST 12-16. Once
  both cases have `state/CASE/CLIP-SEEN` it passes on finalwait's end. No wake for rates, loads, block-look age or dead
  side watchers: read those at the wake a clip or a restart causes.
- o937 progress recorded 00:08 PST.

**Next step at a wake:** read the probe's line.
- A clip (eps.json): read `rows/CASE/eps.json` and calwatch3.log (it posts the clip's note and the o937 line itself),
  read the other render's block and rate, write one `ttp note` if a told time moved by over 30 min, then
  `touch /home/smarton/fasth3/data/t1895-author/state/CASE/CLIP-SEEN` and wait again with the same probe.
- A restart: as above (RESTARTS, one copy, record in `author/order6367/`, `--reply` to ltx-rt-mac, new time in a note,
  `cp RESTARTS RESTARTS.seen`). A waiter ended without the clip or a job gone over 15 min: restart the way the waiter
  does (`author/rewatch6367.sh`), never two copies.
- Both clips seen and finalwait ended: `rows/final/FINAL.txt`, A-R rows to ltx-rt-mac (rule RULE-v2-author as frozen,
  no verdict, notes under 900 characters by `--reply`), ROWS note, o937 receipt, release our hold-list entries.
- 13:00 PST 12-16 with a clip not done: a ROWS note with the real end time; yyz2-d26u08's hold entry (agreed 14:00 PST).

## State at 10:40 PST 12-16 (run 7997, hand-off waiting)

- 5 of 6 authors' clips are done and calibrated. ex2 s46: clip 10:04 PST on yyz2-d26u08 (243 frames, export sha256
  30777565823c42dc), calibrated 10:16-10:18 PST on yyz2-c21u08: three runs, all values identical, every epsilon 0, pending
  none (`rows/ex2-s46/eps.json`; D-R lossless rgb PSNR mean 19.774 dB, min 14.042 dB; delivered 19.728 / 14.073).
  `state/ex2-s46/CLIP-SEEN` touched. Told 09:05-11:05 PST: no move over 30 min.
- ex2 s45 (yyz2-c31u02, job ref-ex2-s45-r1, python pid 23980): all six forwards ended 09:45:54 PST; decode running, no
  frames at 10:31 PST. Other decodes took 49-77 min: clip about 10:50-11:05 PST (told about 10:45 PST), calibration about
  15 min later (calwatch3), then finalwait (final1895c, run 7675, alive: it polls every 5 min) freezes over all six and
  writes the A-R rows. Freeze and rows told about 13:00 PST, latest 15:00 PST.
- Restart record bound (update of 00:22 PST, ltx-rt-mac's note 93b8a8442c1398b9, whose own text this run could not
  read: applied from the coordinator's summary): `author/bind6367r1.py` wrote key `ex2_s45_restart_1` into
  `author/MANIFEST-ADDITIONS.json` (sha256 152b21bed99e65a4..., predecessor 18a376e1...; commit 5c04ce98c979) and added
  the two resumes the list lacked (ex2-s46 16:33 PST 12-15, ex2-s45 23:56 PST 12-15). It states: checkpoint = state
  after forward 4 block 7, execution continued at block 8; tensor and file sha256; forward00-02.pt; source, loader,
  dependencies, inputs, recipe (read again on the box after the restart: equal); the resume contract; the gaps (the
  checkpoint file is kept nowhere; file sha256 not checked at read-back; the key does not cover text conditioning;
  model code not read for other state or draws; no before/after pair of a computed block; microcode not recorded);
  the order-6316 proof is listed, not reused (loader e3c4f9ff, the restart ran 48168ddb: 10 added lines, loop threads
  only); nothing claimed about an unbroken render or whole-render bytes. `records6367.py` also filled
  `cases.ex2-s45.moved`. ltx-rt-mac told: note e3c0b733b9406254 (926 characters: over the 900 I hold notes to; filed).
- FastH3's CPU-only hold on yyz2-d26u08 released 10:36 PST (nothing of ours runs there); tt-buddy told (note
  bbb42aece55c489d). The yyz2-c31u02 hold (until 14:00 PST) stays: the ex2 s45 decode and task 1940.
- o937 progress recorded 10:37 PST.

**Next step at a wake** (probe `tt-project/t1895/probe1895.sh 1797454800`): as in the 00:10 PST section. ex2 s45's
eps.json: read it, fill `after_the_restart.clip_R` of the binding by a line in NOTES only (the manifest key stays as
bound; the export sha256 is in `rows/ex2-s45/R.sha256`), touch `state/ex2-s45/CLIP-SEEN`. finalwait ended: FINAL.txt,
A-R rows to ltx-rt-mac by `--reply` (check the length before sending), ROWS note, o937 receipt, release the yyz2-c31u02
hold only if task 1940 no longer needs it (else update its note).

## State at 12:06 PST 12-16 (run 8036)

- Why this run woke: ex2 s45's clip ended 11:06 PST on yyz2-c31u02, but its D-R calibration was missing 45 min later.
  Cause (calwatch3.log of run 7711): the copy of R to yyz2-c21u08 failed at 11:10, 11:31 and 11:40 PST while that
  box's ssh route was down (11:27-11:45 PST per Quad; no chip fault, no reset). The box answers again (my one read at
  11:55 PST: rc 0); calwatch3's fourth try started 11:55:33 PST (128 of 243 frames at 11:57 PST) and was cut at
  about 12:05 PST (`tar: Unexpected EOF in archive`): the rig did not answer again (my read at 12:08 PST: rc 124 after
  20 s; calwatch3's look at 12:10 PST got no answer either). Nothing of the calibration failed or ran.
- Copy of R replaced (12:17 PST): calwatch3 sent the whole clip (266 MB) as one tar stream through the project host
  and tried the rig every 5 min; both yyz2 hosts are reached through a loopback forward, and streams over it now pass
  a burst and then stall. `ttp detach --stop calwatch3` (this task's own job of run 7711; it was in its sleep), then
  `ttp detach rcopy1 --resumable -- bash tt-project/t1895/author/rcopy1895.sh ex2-s45 yyz2-c31u02` (run 8036):
  leg 1 rsync --partial yyz2-c31u02 -> project host `/home/smarton/fasth3/data/t1895-author/R/ex2-s45` (16 of 243
  frames there at 12:14 PST), checked with `sha256sum -c R.sha256`, mark `VERIFIED`; leg 2 rsync --partial to the rig,
  only after one `timeout 15 ssh ... yyz2-c21u08 true` gave rc 0 (another rc: logged, next read no sooner than 10 min
  later, mark `.rigdown`), checked there, mark `COPIED`; then the unchanged `calib1895c.sh watch "ex2-s45:yyz2-c31u02"`
  under `timeout 900` (it sees COPIED, starts the box run, pulls the rows, posts the note and the o937 line). The
  calibration recipe (calib1895c.sh box, acc1895author.py) is not touched. The helper posts a note and an o937 line
  about every 100 min. Its end: rc 0 with `rows/ex2-s45/eps.json` here, rc 6 with `rows/ex2-s45/FAILED` (read it; to
  try again remove FAILED and `.idle` there and start the helper again), rc 75 after 80 looks.
  finalwait (run 7675) still runs unchanged and starts the final step once eps.json is here.
- ltx-rt-mac's note 189e4a84fa7a4d4e (bind the text-conditioning source and input identity from kept evidence, mark
  what cannot be recovered unverified, keep the three gaps, no restart, no new render): done. `author/bindtext189e.py`
  wrote key `ex2_text_conditioning_1` into `author/MANIFEST-ADDITIONS.json` (sha256 ab2fd876032ed71b..., predecessor
  152b21bed99e65a4..., commits 1b45647e0470 and 2b29930db1b5); key `ex2_s45_restart_1` is byte-for-byte as bound
  (checked: same hash of the key before and after). Record: `author/order6367/ex2-text-state-source.txt`; the 36-line
  text encoder list is kept as `author/order6367/SHA256SUMS.h3-text` (sha256 e3406ad5e004163c...).
  Bound: text-state.pt 9e7b1c56ad318661... (56163965 bytes; equal on the making box's log, the pull, the project host,
  SEED-ex2.sha256 and yyz2-c31u02 at 12:02 PST); its declared inputs (prompt 9add9ef7..., pictures b4c94e90... and
  1fcb7013..., 243 frames, 1344x768: equal to the in/ files of the manifest); made 10:07-10:10 PST 12-14 on
  yyz2-d30u08 (14 threads) by text1895a.sh c5325b51... and ref1517.py ae6ea518... (staged MANIFEST.sha256
  379a6f8f...), text encoder checked against the 36-file list at 10:06:58 PST; read back by both processes of the
  ex2-s45 render (run.log lines 5 and 160) behind the job's SEED-ex2.sha256 check and the loader's six-field check;
  the loader that made it and the restart's loader 48168ddb... differ by 116 added lines, none in the conditioner.
  Unverified (7 lines in the key): nothing on yyz2-d30u08 can be read again; the box's own MANIFEST.sha256 was not
  hashed in the log; no per-file encoder hashes from the box; packages beyond torch and diffusers, python, kernel,
  CPU of that box not recorded; the authors' source there bound by its commit file only; one computation only; no
  hash of the loaded conditioning across the restart. Answered: note 228ea2fec982f553 (896 characters).
- Box notes taken: yyz2-c21u08 cleared from 11:45 PST (one read before use: rc 0). yyz2-c31u02: Quad's chip jobs
  12:30-22:30 PST may power-cycle the host; no render of this task runs there, the forward states of ex2 s45 are on
  the project host (`state/ex2-s45/`), only the copy of its clip to yyz2-c21u08 was in flight.
- Order o1077 (message 6745) is for tasks 1971 and 1998; nothing here changed for it.

### 12:30 PST 12-16 (run 8036, hand-off waiting): helpers restarted with paced rig reads; next step

- yyz2-c21u08 gave no answer again at 12:27:41 PST (rc 124 in 15 s; reads so far: 11:55 PST rc 0, 12:08 PST rc 124,
  12:27 PST rc 124). No reset, kill, tunnel or key of ours; its route is Quad's and tt-buddy's to clear.
- Why a second restart: the harness's ssh never backs off on a loopback forward, and the unchanged 60 s polls of
  `calib1895c.sh` (line 92) and `final1895c.sh` (line 76) would keep reading a rig that is down (the 11:55 PST box
  note: next read no sooner than 10 min later, never a retry loop). `author/shim1895/ssh` now stands first on the
  helpers' PATH: before a call to the rig it does one `timeout 15 ssh ... true` (unless one passed in the last 45 s);
  no answer: mark `state/rig-c21u08/down` (+ a line in `down.log`), rc 255, and every call to the rig fails at once
  for 10 min. Other hosts pass through. Checked: yyz2-c31u02 passes; a second rig call right after the failed read
  was refused in 0 s. The drivers calib1895c.sh and final1895c.sh are byte-for-byte unchanged.
- Running now (both detached from run 8036, `--resumable`):
  `rcopy2` = `bash tt-project/t1895/author/rcopy1895.sh ex2-s45 yyz2-c31u02` (log `state/runs/8036/rcopy2.log`;
  29 of 243 frames on the project host at 12:28 PST; the harness's rsync resumes by itself after a cut);
  `finalwait3` = `bash tt-project/t1895/author/finalwait1895.sh` (`--step none`; `final1895c.sh wait` behind the shim;
  log `state/runs/8036/finalwait3.log`). Stopped by this run through `ttp detach --stop`: calwatch3 (run 7711),
  rcopy1 (run 8036), finalwait (run 7675), finalwait2 (run 8036, held at the occupancy gate of g15blx04).
- Wait: `tt-project/t1895/probe1895b.sh 1797467400` (16:30 PST 12-16). It wakes on rows/final/FINAL.txt, on
  finalwait3's end, on rows/ex2-s45/FAILED, on rcopy2's end without eps.json, or at the time.
- Next wake, in order:
  1. Read `rcopy2.log` and `finalwait3.log` (tails only) and `state/rig-c21u08/down.log`.
  2. rows/ex2-s45/eps.json here: add the line `after_the_restart.clip_R` to NOTES only (export sha256
     70802b3e3d99454227264d74f7aae8cdae270725cc2548d6500201d50a7843e4, 243 frames, from rows/ex2-s45/R.sha256;
     the manifest key `ex2_s45_restart_1` stays as bound) and `touch state/ex2-s45/CLIP-SEEN`.
  3. rows/final/FINAL.txt here: read it; send the rows to ltx-rt-mac with `ttp note --reply 5bcf94692d604a20`, each
     note under 900 characters, lossless and delivered rows apart, the tool's pass or miss per line by the frozen
     RULE-v2-author.json with its sha256, the gaps kept (text-conditioning unverified items, ex2-s45's restart),
     no verdict; `ttp note "ROWS a-fl acceptance author: ..."`; `ttp obligation receipt o937 "<evidence>"`.
  4. finalwait3 ended rc 6 with "not through after 60 min": the rig dropped during the box run; read the rig once,
     then start `finalwait1895.sh` again under a new name (the box run keeps its own lock and DONE mark).
  5. rcopy2 ended rc 6: read rows/ex2-s45/FAILED; if the cause was a host that could not be read, remove `FAILED`
     and `.idle` there and start the helper again. rc 75: 80 looks without the rig; say so and start it again.
  6. Still missing after the author rows, named as missing in every hand-off: VBench rows from the scorer, the
     faster claim, playback and sound reviews (others'), and ltx-rt-mac's verdict.
- Orders o1077 (message 6745) and o1078 (message 6753) are for other tasks (1971, 1998; 1990): nothing changed here.

## State at 13:00 PST 12-16 (run 8070, hand-off waiting; this section wins over the 12:30 PST one where they differ)

- Why this run woke: three spec updates. (1) 12:47 PST: a login to yyz2-c21u08 takes about 11 s over the relayed route;
  use a 30 s connect timeout and one retry before the box counts as unreachable. (2) yyz2-c31u02, Quad's chip jobs
  12:30-22:30 PST: no render of this task runs there. (3) root checkout: `tp-commit --check` lists none of ours.
- Found: leg 1 of the copy ended 12:49 PST (R of ex2-s45 on the project host, `R/ex2-s45/VERIFIED`, 245 lines of
  R.sha256 match, export sha256 70802b3e3d994542...). The rig read right after it (12:49 PST, rc 124) was a misread of
  our own: rcopy1895.sh's `timeout 15 ssh ... true` ran through the shim, which did its own login first (it passed:
  `state/rig-c21u08/ok` is from 12:49 PST), so two logins of about 11 s had to fit in 15 s. The 12:08 and 12:27 PST
  reads had the same 15 s limit; whether the box was down then is not known from them.
- Fixed (commit 79575300f068): `author/shim1895/ssh` reads the rig with `timeout 50 ssh -o ConnectTimeout=30 ... true`,
  one retry after 5 s, only then `down` for 10 min; every call to the rig gets `-o ConnectTimeout=30` ahead of the
  caller's own value (ssh keeps the first). `author/rcopy1895.sh`: rig_up under `timeout 160`, SSHO ConnectTimeout=30.
  calib1895c.sh and final1895c.sh are byte-for-byte unchanged (their ssh goes through the shim).
- Running now: `rcopy3` (run 8070, `--resumable`, log `state/runs/8070/rcopy3.log`): the rig answered at 12:57 PST,
  leg 2 (rsync --partial, 266 MB, about 20 min at leg 1's pace) runs; then COPIED, then `calib1895c.sh watch` (box run
  about 3 min), eps.json here. `finalwait3` (run 8036) unchanged: it sees eps.json within 5 min and runs the final
  step (freeze over all six, six case records, rows/final/FINAL.txt). Stopped: rcopy2 (run 8036, `ttp detach --stop`).
  Expected: eps.json about 13:25 PST, FINAL.txt about 13:45-14:15 PST.
- Wait: `tt-project/t1895/probe1895b.sh 1797462000` (15:00 PST 12-16; the probe now names rcopy3 of run 8070).
- Next wake: steps 1-6 of the 12:30 PST section, with `state/runs/8070/rcopy3.log` in place of rcopy2.log.

## State at 13:35 PST 12-16 (run 8078, hand-off done; this section wins over the ones above)

- Step 2 of the 12:30 PST section: `after_the_restart.clip_R` of ex2-s45: export sha256
  70802b3e3d99454227264d74f7aae8cdae270725cc2548d6500201d50a7843e4, 243 frames (line 244 of rows/ex2-s45/R.sha256; the
  manifest key `ex2_s45_restart_1` stays as bound, the file is not rewritten). `state/ex2-s45/CLIP-SEEN` touched 13:16 PST.
- Helpers ended well: rcopy3 (run 8070; leg 2 done 13:00 PST, calibration of ex2-s45 three identical runs, eps.json here
  13:03 PST) and finalwait3 (run 8036; freeze over the six controls 13:05:12 PST, six case records, FINAL.txt 13:11 PST).
- Author rows are final: `/home/smarton/fasth3/data/t1895-author/rows/final/` (FINAL.txt 142 lines, sha256
  25e990bdbc02951b10f6b62a1379313f16ca2cc005e9e85807be34ab56153017; `sha256sum -c SHA256` 7 OK). Rule
  RULE-v2-author.json sha256 a8215c79ca75c89e75ef723d3091dc1fe91c6828219c6ef976e240f346310743, epsilon 0 on every gate.
  The tool's result, gates missed of 12 (3 metrics x mean, min x lossless, delivered): ex4-s45 MISS 12, ex4-s46 MISS 12,
  ex2-s45 MISS 6 (the six means), ex2-s46 MISS 7, ex5-s45 MISS 12, ex5-s46 MISS 12. No verdict of ours.
- Sent to ltx-rt-mac 13:27 PST as replies to 5bcf94692d604a20 (texts in `drafts/author-final/note1..4.txt`):
  de4f31051462d49a (rule, epsilons, result per case), 92200fef60d10954 (lossless rows), e8e402d23e3e410c (delivered
  rows), 47dd8d35ccf83ef3 (what the rows rest on, what is missing). `ROWS a-fl acceptance author:` note written;
  `LIST a-fl cohort:` note repeated; receipt on o937 recorded 13:28 PST.
- Updates of 13:18 PST: o1077 (tasks 1971, 1998): here only that the flicker row stands beside the Sol rows (done in the
  hand-off's message). o1081: no new device job here; the cohort is frozen.
- Nothing of this task runs: process reads at 13:33 PST on yyz2-c21u08, yyz2-d26u08, yyz2-c31u02 (no ref1517, acc1895,
  calib1895 or final1895 process) and on the project host. Ledger entries 10612 and 10785 (renders that ended) closed.
  Kept on purpose, they hold the evidence of the rows: 10480 and 10826 (yyz2-c21u08), 10538 (yyz2-c31u02), 10481 and
  10825 (yyz2-d26u08).
- Still missing, not this task's to make: VBench rows (the list is `/home/smarton/fasth3/data/flash-sol/
  a-fl-acceptance/scorer/LIST-a-fl-cohort.txt`, 15 lines, nothing scored), the faster claim (protocol row 5, after
  ltx-rt-mac's quality reading), playback and sound reviews, ltx-rt-mac's verdict.
