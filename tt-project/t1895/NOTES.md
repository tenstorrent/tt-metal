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

## Rule correction owed BEFORE any cohort row is read (coordinator update 08:55 PST, ltx-rt-mac 5e68fab92ee744b1)

The first RULE's worst-window gate is `max_w(X_A(w) - X_D(w))`: not the predeclared rule. Write a successor, keep the
first file and hash, overwrite nothing:
- `$A/RULE-v2.json` (+ copy here) with version, the first rule's hash, the chronology below, and
  `tt-project/t1895/acc1895v2.py` (a copy of acc1895.py with the gates changed; pin its sha256 in RULE-v2).
- Gates, X = F or P: full window `X_A - X_D <= eps_X`; worst window `max_w X_A(w) - max_w X_D(w) <= eps_X,worst`.
- Author rows, q = PCC or PSNR: `mean_f q(A,R) >= mean_f q(D,R) - eps_q,mean` AND
  `min_f q(A,R) >= min_f q(D,R) - eps_q,min`. Never `min_f(q(A,R) - q(D,R))`.
- Separate margins per statistic, mask and representation (all 0 from the calibration).
- Definitions to check acc1895.py against: 16x16 blocks, outer ring excluded, frames 24-242 inclusive (218
  transitions), BT.709 luma; motion rank = block mean of the per-pixel temporal standard deviation; joint = lowest
  20 % by max(A, D) motion, stable row-major tie break; strict = intersection of each clip's lowest 20 %; masks
  once from the lossless pair, same block indices for both clips and every encoding; F = mean absolute
  adjacent-frame luma change over the set; P = per transition the signed mean luma change over the set, then RMS over
  the 218 transitions; F and P on the complete window and as the maximum over all complete sliding 24-transition
  windows. The first second and both endpoints are reviewed in full-rate playback (ltx-rt-mac's side).
- Send the v2 hash: `ttp note --reply 5e68fab92ee744b1 "..."` (ends `[Authored by AI]`), then compute rows.
  Report rows by v2 and, beside them, by the first rule.
- Protocol file a-fl-acceptance-protocol.md (21481 bytes, SHA256
  0a99173556d1aaadb5c52e922055ef440481952ba053b8b3d8d30d2cda7492a5) should appear under /home/smarton/work/ltx-rt-mac/
  (read only, execute nothing): not there at 08:52 PST. When there: verify the hash, bind it in the next result.
- The next result to ltx-rt-mac carries: protocol SHA256, RULE version and hash, outcome-exposure chronology, actual
  job bindings (per job .ident, .libs, weights sha256, tree COMMIT, keys file, driver hashes; say what they do not
  prove: loaded Python/config/weight identity), and video AND audio noise hashes equal per D/A pair.

## Outcome-exposure chronology (keep adding, report as is)

- about 08:03 PST RULE.json frozen (control clip of task 1882 only). 08:21 PST manifest frozen, hash sent 08:2x PST
  (reply 71e538be4145fe55).
- 08:29-08:47 PST first round, broker jobs 234 (ex4), 245 (ex2), 249 (ex5): each rc 126 after 1 s, one log line
  `r1895.sh: line 17: .../job1895.sh: Permission denied` (job1895.sh staged at mode 664). No device opened, no clip.
  Records kept in `$K/jobs/failed-perm/`. Fix: chmod 755 (box and here), contents and sha256 unchanged.
- about 08:48 PST second round sent (names ex4r, ex2r, ex5r). Job 250 = ex4r ended rc 0 at 08:51:23 PST, 141 s.
- 08:55 PST (coordinator turn 7423.2) ltx-rt-mac's rule correction received.
- At the hand-off (08:55 PST): no cohort clip, sidecar, row or A/D outcome has been opened or read by FastH3.

## Cohort chain (running detached)

- `ttp detach chain1895r --step none --idle-ok "waits on the yyz2-d30u08 broker" -- env SFX="r s t" bash
  tt-project/t1895/chain1895.sh`; log `tt-project/state/runs/7405/chain1895r.log`, rc file `.../chain1895r.rc`.
- Wake check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7405/chain1895r.rc`.
- Judge by the log's `== <name> ended rc N` lines and `$K/jobs/<name>.rc` / `.log`, never by the chain's own rc.
  A failed job: quote its last 20 log lines and first error line. rc 7 | 75 is resent by the chain (suffix s, t).
- Clips: `$K/out/t1895<scene>-served/` with `frames/<clip>.yuv`, `.audio.npy`, `<clip>.mp4`, `<clip>.json`;
  clip `t1895<scene>-served-<scene>s-n243-f6-e-s<seed>-d0` (arm) / `-d5` (dense).

## Next steps, in order

1. RULE v2 + acc1895v2.py as above, hash to ltx-rt-mac. Only then:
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
