# Task 1465: Flash port at its 4-forward grid on the stream request; served tracking shot on seeds 42 and 43

Order o569 (message id 3774). Rows only: no code, no default changes (`no_push`). Times are PST.
Rule addendum, written before any clip: `/home/smarton/fasth3/private/flash/RULE-add-1465.txt`
(sha256 710441ad413550be6bff9d1ad9e7f0675a697be88724b82116ae0636747f4513).


## State in run 5488 (12-07 22:40 PST) - READ THIS FIRST

- Final head of task 1463: t1463-land ddc859a8060ce242068819d82414155ab47a401f (coordinator update 22:28 PST).
  Its tree for my jobs: `/home/smarton/fasth3/data/t1465/port/tree-ddc859a8060c` (build key 8dd303a1d6d0).
- Host-mix rule addendum, written 22:31 PST before any host-mix clip:
  `/home/smarton/fasth3/private/flash/RULE-add-1465-hostmix.txt`
  (sha256 34cbb452fd206e8e335eba6aed7af6d82dc2e3f10fb3871836d26bf8d7b65f08). Arms D (device mix, as served) and H
  (host float64 mix, driver only). P1 = hedgehog ex4 first+last, seed 44, 243 frames (the judged pair); P2 = same at
  107 frames (beside task 1420's CPU reference); P3 = tracking shot seed 44 only if a job has room.
  Line on P1: DIFFERS when mean luma at frame 8, 24 or 120 moves more than 0.5 grey level, or PSNR of the last frame
  against the last picture moves more than 1.0 dB; else NOT VISIBLE. Crops and difference frames before numbers.
- Device jobs used: 729, 746 (served), 995 (below) = 3 of cap 8.
- Job 1 of the port: chain `s41`, label `flashs41`, blx04 job 995 submitted 22:32 PST, plan
  `wex4s-n243-f4-e-s44,ex4s-n243-f4-e-s44,ex4s-n243-f4-e-s42,ex4s-n243-f4-e-s43,ex4s-n243-f4-e-s44-r1`.
  Done marker `tt-project/t1465/s41.done`; detach rc `tt-project/state/runs/5488/s41.rc`;
  clips `/home/smarton/fasth3/data/t1465/out/flashs41/`.
- Still to run, one job of mine in the line at a time (launch line in "Next steps" below, with
  `PORT_SHA=ddc859a8060ce242068819d82414155ab47a401f`):
  - `flasho61`: `wmos-n243-f6-t-s42,mos-n243-f6-t-s42,mos-n243-f6-t-s43` (arm O, tracking shot)
  - `flashs42`: `wmos-n243-f4-t-s44,mos-n243-f4-t-s44,mos-n243-f4-t-s42,mos-n243-f4-t-s43,wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s42,mos-n243-f6-t-s43`
  - `flashm1` (host-mix pair; label `flashm*` and tokens `hostmix`/`devmix`/suffix `-hm` are IN the driver and scripts since 22:55 PST; check and CPU-only collect pass; no `w` clips, they keep no lossless frames and no seconds are read):
    `hex4s-n243-f8-e-s44,hex4s-n107-f8-e-s44,hostmix,hex4s-n243-f8-e-s44-hm,hex4s-n107-f8-e-s44-hm` (about 460 s of 570; the tracking-shot pair P3 has no room in it)
- Host-mix arm design (driver only): the 8-step pipeline keeps the fused float32 states of both time embedders in
  `pipeline._time_embedder_states` (keys `time_embedder`, `endpoint_time_embedder`). Token `hostmix` builds
  `MiniMaxH3FlashTimeEmbedding(time=..., endpoint=..., gate=pipeline.hyperflow.gate, width=time_embed_dim)`, patches
  `pipeline._timestep_rows` to return `(emb(t, e), None)`, sets `transformer.temb_from_host = True`, releases traces,
  marks buckets cold and empties the AdaLN row plan's segments (`plan.segments = []`; never `_adaln_plan = None`: tables are not re-allocated while a trace is live), releases only the denoise traces (`_release_denoise_traces`, the audio trace stays) so no device-mixed row is reused.
- CPU reference on record for 8-step HyperFlow: task 1420, authors' code float32 on CPU (AMD EPYC 9354P, 28 threads),
  hedgehog ex4, 107 frames, 1344x768, seeds 42/43/44: `/home/smarton/fasth3/data/t1420/notes-out/*.txt`,
  `tt-project/t1420/NOTES.md`.
- Notes still owed: `ROWS flash port 4 forwards`, `ROWS flash vbench port O`, `ROWS hyperflow host mix`.

### Added 23:10 PST 12-07 (run 5488, after the 5th compaction)

- Wrapper `tt-project/t1465/seq1465.sh` (detached as `seq1465`, rc file `tt-project/state/runs/5488/seq1465.rc`, log
  `tt-project/t1465/seq1465.log`): waits for `s41.done`, then runs one chain at a time, in this order:
  `s42` (label flashs42: the port's tracking shot at 4 and 6 forwards, seeds 44/42/43, arm S),
  `o61` (label flasho61: arm O at 6 forwards, tracking shot, seeds 42 and 43),
  `m1` (label flashm1: served 8-step HyperFlow, device mix then host float64 mix, 243 and 107 frames, seed 44).
  Each chain may use 2 jobs; a chain whose `.done` reads 0 is skipped on a relaunch; it stops on rc 99 or 17.
  Relaunch after a reboot: `ttp detach seq1465 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1465/seq1465.sh`.
- Driver: the host mix takes its width and freq_dim from the turbo pipeline's fused weights
  (`_time_embedder_states`: `linear_2.weight.shape[0]`, `linear_1.weight.shape[1]`). The device path and Flash's host
  class use the same `Timesteps` projection (cos first), so the host arm differs from the device arm only in where
  and in which precision the two embeddings are mixed. CPU-only collect of the current driver passes (23:08 PST).
- Next: when `s41.done` exists, post the 4-forward stream clips in `/home/smarton/fasth3/data/t1465/out/flashs41/`
  (`post1465.sh` through `fasth3-cpu`), note `ROWS flash port 4 forwards`; then wait on `seq1465.rc` and post per chain.

### Added 23:25 PST 12-07: P2 of the host-mix pair is the start-picture request

- Task 1420's CPU reference is the hedgehog ex4 START PICTURE ONLY request (`ref1420.py --image`, fl2va, no last
  picture), 107 frames. The rule's P2 line named two different requests. Correction written before any host-mix clip:
  `/home/smarton/fasth3/private/flash/RULE-add-1465-hostmix-P2.txt`
  (sha256 86650a80eb3e01b4a7c46b700bb40178f5cf95599a6fadb0035e7c93fc1b8d93): P2 = `hex4s-n107-f8-a-s44` and its `-hm`
  twin; pixel rows against the reference only if the clip's start-noise sha256 equals
  `/home/smarton/fasth3/data/t1420/noise-s44/noise.json` (video 5c0f495aef45..., audio 52374fc7a302...).
- Chain m1's plan is now `hex4s-n243-f8-e-s44,hex4s-n107-f8-a-s44,hostmix,hex4s-n243-f8-e-s44-hm,hex4s-n107-f8-a-s44-hm`
  (input check and collect pass). The wrapper was stopped (`seq1465`, rc 137 by my own stop) and started again as
  detached job `seq1465b`: rc file `tt-project/state/runs/5488/seq1465b.rc`.

## State at the hand-off of run 5405 (12-07 19:45 PST)

- Served part DONE: chain pan2, blx04 job 746 (exit 0, 3 clips, `out/hffm4/`), post clean (19:13 PST). Noise hashes match
  the expected ones on all three seeds; seed 44 equals task 1429 job 567's clip (crc32 a7b65813). `consumed` holds `served`.
- Note `ROWS flash pan 3 seeds` posted in 2 parts (texts: `/home/smarton/fasth3/data/t1465/post/notes/pan3.txt`, `pan3b.txt`).
  Line 8 (table `/home/smarton/fasth3/data/t1465/post/PAN.txt`): served step 1.29 / 1.17 / 1.68 on seeds 44 / 42 / 43, mean 1.38;
  S6 1.67 / 1.79 / 1.60, mean 1.69 against the three-seed limit 1.72 (holds); as written (1.61) S6 misses on s44 and s42.
  A6 and A4 mean 1.79 (miss). Kept holds on the mean for every arm. The two reads disagree for S6: the coordinator decides.
  Swim against served on s42 and s43 is NOT evidence: the static masks do not overlap (iou 0.00-0.03, bgviz mask pictures).
- Looked at: hitch sheets s42 and s43, centre crop sheets s42 and s43, bgviz mask s42:S6. Served clips show no seam,
  double subject or cut.
- Task 1463 still `queued` at 19:40 PST: the port jobs wait on its final head. Jobs used: 2 of 8 (729, 746).

### The 18:50 PST update (arm O beside arm S on the tracking shot, seeds 42 and 43) - plan

Rule fixed before the clips exist: S is not worse than dense when the 3-seed mean of S minus O is at least -0.004 on each
of subject_consistency, background_consistency, imaging_quality and no background-stability row (S against O) is over 1.10.
Seed 44 on record: S - O background -0.0131 (S 0.9130, O 0.9261), bg-stability ratio 0.89
(`/home/smarton/fasth3/data/t1445/post/vb/ROWS-flash-vbench-port.txt`, `/home/smarton/fasth3/data/t1445/post/BG-SvO.txt`).
The miss was at 6 forwards (clips `flashS-/flashO-mos-n243-f6-t-s44`), so the new clips are 6 forwards.

- `chain1465.sh` now takes labels `flasho*` (arm O; `runp1465.sh` already set its keys). Dry check passed:
  `runp1465.sh 10155687b2b4 flasho61 check wmos-n243-f6-t-s42,mos-n243-f6-t-s42,mos-n243-f6-t-s43 -`.
- Job 3 (label `flasho61`, arm O): plan `wmos-n243-f6-t-s42,mos-n243-f6-t-s42,mos-n243-f6-t-s43`.
- Arm S at 6 forwards, seeds 42 and 43, same head: job 2's second plan (`wmos-n243-f6-t-s44,mos-n243-f6-t-s44,
  mos-n243-f6-t-s42,mos-n243-f6-t-s43`) is now REQUIRED, not optional. If job 2 runs out of time before it, run it as
  the main plan of one more `flashs43` job. (If the final head is still 10155687b2b4, task 1445's S6 clips at s42 and s43
  are the same head and noise: compare sha256 of frames with the new ones; equal = say so.)
- Order of jobs, one at a time: `flashs41` (stream 4 forwards, the seconds), `flasho61` (arm O), `flashs42` (pan 4 and 6).
- After the jobs: `post1465.sh flashs41 flashs42 flasho61` (exports `clips/flash?-*-raw.mp4`), then
  - VBench: a list file for `tt-project/harness/bin/fasth3-score --list FILE` (line: `<clip-raw.mp4> <tag>
    subject_consistency,background_consistency,imaging_quality <log file>`), NO route option, started with
    `ttp detach vb1465 --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list FILE`.
    Exit 75 route none: wait on `tt-project/harness/bin/fasth3-score-bean up`.
  - background-stability S against O: as `tt-project/t1445/final1445.sh` lines 51-57 (pairs file `<key>:SvO <O clip> <S clip>`,
    `fasth3-cpu python t990/bgstab.py --pairs P --out J --viz DIR`, then `t1429/bgrows.py J`).
  - crops and difference videos of S against O looked at BEFORE the numbers are quoted.
  - note `ROWS flash vbench port O` under 1,100 characters: O per seed, S - O per seed and 3-seed mean, the bg rows,
    one sentence (S worse than dense on the tracking-shot background, or seed 44 was noise).
- Box option (yyz2-d35u08 after task 1467's `ROWS lane beanfield broker`): not taken so far; blx04 is the default.

## State at the hand-off of run 5396 (12-07 18:50 PST)

- Served job **729** (chain `pan1`) hung at load and left 0 clips: started 18:28:31 PST, no output after the first four
  permute kernels compiled (3 s after the mesh opened, at the first device program, before the `pin staging` line), ended
  by the broker's hang detector at 18:34:01 PST (status `hung`, exit 130, 341.3 s). The broker then held the device and
  reset the mesh itself (hold 741, health-gate 742, fabric-check 743, recovered 18:36:34 PST). Log:
  `/var/log/tt-device-broker/2026-12-08_020210_729.log`; our side: `/home/smarton/fasth3/data/t1465/out/hffm4/run.last.log`.
- Cause, as far as it can be shown: not the rig. The next job in the line, 733 of task 1466, used the same build
  (`worktrees/t1442-build` through the `t1140-land` link), the same upscaler load and compiled the same four permute
  kernels cold (same hashes) in its own cache, went on and passed (exit 0, 391.3 s). All kernel compiles of 729 had
  finished (last cache file 18:28:51 PST, no lock files). It reads as a one-off stall of the first device program of
  that process; host load was about 70 then. Not known: why that program stalled.
- Retry (one): chain **`pan2`**, same label `hffm4`, same plan, detached as `chain1465s2`
  (`state/runs/5396/chain1465s2.{log,rc}`); it submitted broker job **746** at 18:46 PST (third in the line then).
  `after1465.sh pan2 hffm4` runs detached as `post1465s2` and writes `post-served.done`. The old marker is kept as
  `post-served.done.729`; `probe1465.sh` now names `pan2`. Jobs used: 2 of the task's 8 (729, 746).
- If 746 hangs the same way: do not retry a third time on this rig. Quote its last 20 lines, and render the served clips
  with task 1466's cache layout instead (its run script `t1466/run1466.sh` is the passing twin), or hand the cells
  `served-pan-s42`, `served-pan-s43` back as not run.
- Task 1463 was still running at 18:46 PST (land head 10155687b2b4): no port job yet.

## State at the hand-off of run 5380 (12-07 18:13 PST)

1. Served side (update of 17:40 PST: start with the part that needs no final head).
   - Chain `pan1` (detached as `chain1465s`, `state/runs/5380/chain1465s.{log,rc}`) submitted blx04 broker job **729**
     at 18:02 PST: label `hffm4` (the served driver wants a label starting `hf`; the broker ID and CONFIG are
     `flash-t1465-pan1` / `flash-t1465-hffm4`), tree 74d30a3909cd (as served, 8 full-size forwards), plan
     `mos-n243-S-t-s44,mos-n243-S-t-s42,mos-n243-S-t-s43`, 600 s preemptable. Queued behind other tenants at 18:10 PST.
     Seed 44 comes first as the twin of task 1429's job 567 (crc32 a7b65813, step 1.29, kept_min 0.095) and warms the
     process; seeds 42 and 43 are the new cells.
   - `after1465.sh pan1 hffm4` (detached as `post1465s`) waits for `t1465/pan1.done`, runs `post1465.sh hffm4`
     (CPU, fasth3-cpu per command) and writes `t1465/post-served.done` = "<chain rc> <post rc or none>".
   - Outputs: clips and records `/home/smarton/fasth3/data/t1465/out/hffm4/`; rows `/home/smarton/fasth3/data/t1465/post/`
     (`PAN.txt` = line 8 on three seeds from `pan1465.py`, `HITCH-hffm4.txt`, `BG-mos-*.txt`, `ROWS.txt`, `log/post.log`).
   - Expected start noise (first 16 hex digits in the records): seed 42 video 3fde9827836fc7a0, audio 5db5528fac75b9a4;
     seed 43 video 79fed4900cfd250f, audio 0b593d9e242395f4; seed 44 video 756ec1996d7212f7, audio f5a87675ae07fbcc.
     A clip whose noise differs is not a row.
   - Load far over 97 s = the kernel cache was cold (the build path string must be `tt-project/worktrees/t1140-land`).
2. Port side: waits on task 1463's final head (10155687b2b4 if its verdict leaves the land head unchanged; ltx-rt if
   Flash has landed by then). Staged at 18:11 PST for head 10155687b2b4 (`prepp1465.sh` ok; `runp1465.sh 10155687b2b4 flashs41
   check <job 1 plan> -` prints check ok: build 8dd303a1d6d0, flash leaf 914cbb9c38f9). No device job of the port yet:
   - `prepp1465.sh <head>` (through `fasth3-cpu`): tree copy `data/t1465/port/tree-<12>`, reflink copies of task 1445's
     weight leaves and kernel cache into `data/t1465/port/`.
   - `runp1465.sh <head> <label flashs*> <budget>|check <plan> [<optional>|-]`: task 1445's port run script with names
     changed; build read in place from `/home/smarton/fasth3/data/t1445/port/build` (commit 8dd303a1d6d0; no C++
     difference to 10155687b2b4: `git diff --stat 8dd303a1d6d0 10155687b2b4 -- ttnn tt_metal` is empty; the run script
     checks this for the head given). If the final head changes ttnn/ or tt_metal/: `fasth3-build --tree <head>` and
     point `B` at it (a cold kernel cache then; say so).
   - `drive_port1465.py`: task 1445's driver; one change: a plan token may end in `-r1` (the same request rendered
     again under its own name, for the second warm call on seed 44; `post1465.sh` gives it no row).
   - Job 1 (label `flashs41`):
     `wex4s-n243-f4-e-s44,ex4s-n243-f4-e-s44,ex4s-n243-f4-e-s42,ex4s-n243-f4-e-s43,ex4s-n243-f4-e-s44-r1`
     (load about 97 s, warm-up clip, then about 12 s a clip by estimate). Seconds come from the clips that are not the
     process's first of their kind: s44 and s44-r1 are the two warm calls.
   - Job 2 (label `flashs42`), the port's tracking shots on the final head:
     `wmos-n243-f4-t-s44,mos-n243-f4-t-s44,mos-n243-f4-t-s42,mos-n243-f4-t-s43` and, as the optional plan,
     `wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s42,mos-n243-f6-t-s43`.
   - Launch (only when no job of this task is in blx04's line):
     `PORT_SHA=<head> ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1465/chain1465.sh <name> flashs41 <plan> - 2`
   - Then `post1465.sh flashs41 [flashs42]` (rows of RULE.txt lines 1-7 and 9 against served, beside S6 and A4;
     background; seconds with the stage split and the `fasth3-reconcile` line; gap to 8.0 s), VBench only through
     `fasth3-score` (off the box).

## Wake probe

`bash tt-project/t1465/probe1465.sh` exits 0 when the served job's post has ended (`post-served.done`), when the chain
ended over an hour ago with no post result, or when task 1463 has ended. A wake writes what it has read into
`t1465/consumed` (one word a line: `served`, `t1463`), so the probe goes back to waiting on the other.

## Next steps

- Probe says served ended: check `out/hffm4/*.json` (three clips, `done`), the noise hashes, the seed-44 twin against
  job 567, the load time. Open the crop sheets, hitch sheets and difference videos BEFORE quoting a number. Read
  `post/PAN.txt`. Post the note `ROWS flash pan 3 seeds` (served rows; the port's rows from task 1445 beside them; line 8
  read as written and on three seeds per the addendum). `echo served >> t1465/consumed`. A failed job: quote the last 20
  lines of its log and its first error line before naming a cause.
- Probe says task 1463 ended: `echo t1463 >> t1465/consumed`; final head from `ttp task FastH3 show 1463`; prep, check,
  launch job 1, hand off waiting; then job 2; then the post and the note `ROWS flash port 4 forwards`.
- At the end: delete the lossless frames under `data/t1465/out/*/` once the rows are written, post `du -sh`, close
  ledger entry 8076 (blx04) or leave it to its expiry (12-10 17:55 PST); `ttp obligation receipt o569`.

## Not known yet

Everything measured: no clip of this task exists yet.

### Added 23:05 PST 12-07 (real clock; the "23:10" and "23:25" headings above were written at about 22:35 and 22:50)

- Job 995 (chain s41, label flashs41, head ddc859a8060c) ended 23:02 PST, exit 0, all five clips in one job:
  `/home/smarton/fasth3/data/t1465/out/flashs41/flashS-{wex4s,ex4s}-n243-f4-e-s44*.{json,mp4}`, `-s44-r1`, `-s42`, `-s43`;
  lossless frames in `out/flashs41/frames/`. Jobs used: 4 of the task cap 8 (729, 746, 995, and s42's).
- Seconds of the port at 4 forwards on the stream request (first + last picture, 243 frames; each clip's own record):
  s44 warm call 1: clip 11.84 s (encoder 0.41, picture encode 0.16, denoise 9.85, audio 0.06, decode 1.29, unassigned 0.07)
  s44 warm call 2 (-r1): clip 11.46 s (encoder 0.02, 0.17, denoise 9.85, 0.06, 1.29, unassigned 0.08)
  s42: 11.54 s (0.02, 0.16, 9.90, 0.06, 1.30, 0.10); s43: 11.47 s (0.02, 0.16, 9.88, 0.06, 1.29, 0.07)
  forwards 2.51 2.44 2.44 2.44 (set-up 0.07-0.09 s, steady forward 2.44-2.45 s); warm-up clip 31.84 s; host load 35-39.
  4 x 2.44 + 0.07 set-up + 0.02 after the last forward = 9.85; + 0.02 + 0.17 + 0.06 + 1.29 = 11.39; clip 11.46: 0.08 s between marks.
  `fasth3-reconcile` against the 6-forward port on record (task 1445 ROWS.txt l.213-220: 16.39-16.80 s, forward 2.44 s):
  s43 and s44 reconcile on denoise alone (-4.91 s, -4.86 s; clip -4.92, -4.88); s42 does not by 0.40 s, which is the
  encoder (0.43 -> 0.02: the prompt's encode is paid by the first clip with that prompt in a process).
  Author's branch at 4 forwards on record (task 1445, arm A): clip 11.88-12.16 s, forward 2.19 s, decode 1.93, audio 0.41.
  Gap to 8.0 s: 3.46 s. Fewer than 4 forwards is in none of the author's grids: none rendered.
- Running now: `post-s41` (afterp1465.sh -> `post1465.sh flashs41`; writes `tt-project/t1465/post-s41.done`), then the detached
  `postall` (rc `/home/smarton/fasth3/tt-metal/tt-project/state/runs/5488/postall.rc`): afterall1465.sh, one post at a time
  after each chain: s42 -> post1465.sh flashs42, o61 -> post1465.sh flasho61, m1 -> postm1465.sh flashm1 (the host-mix pair:
  writes `/home/smarton/fasth3/data/t1465/postm/`: NOISE-P1.txt, NOISE-P2.txt, PAIR-P1.txt, VERDICT-P1.txt, CRISP-P1.txt,
  crops/P1-*.jpg, crops/P2-*.jpg, clips/P?-DminusH-x8.mp4, ref/more.txt, ref/dcurve.txt, ref/ROWS-ref.txt). Each writes
  `tt-project/t1465/post-<chain>.done` "<chain rc> <post rc|none>".
- The wrapper `seq1465b` started chain s42 at 23:02 PST (tracking shot, port at 4 and 6 forwards, seeds 44/42/43).
- Next step of a wake: `cat tt-project/t1465/post-*.done`; read `/home/smarton/fasth3/data/t1465/post/ROWS.txt` and the sheets;
  judge RULE.txt lines for flashs41; note `ROWS flash port 4 forwards`. After s42+o61: VBench list through fasth3-score
  (no route option), bg-stability S against O, note `ROWS flash vbench port O`. After m1: read postm/, note `ROWS hyperflow host mix`.
- Host-mix P2 against task 1420's reference: its S row on record (more-s44/more.txt): mean 26.04 dB, f8 31.74, f24 27.14,
  f96 27.64; arm D should read near it. CLOSER/NO CLOSER line is in RULE-add-1465-hostmix.txt. Reference hardware: AMD EPYC
  9354P (32 cores), seed 44 on yyz2-d30u08, 107 frames, 1344x768, 8 forwards, authors' code 1dd2f342, fp32.

### Added 23:08 PST 12-07: hand-off state of run 5488 (8 compactions; handed off `waiting`)

- Pulse step of the flashs41 post failed ("FAILED pulse", 23:04 PST): the tool's path in task 1432's
  worktree was swept. `post1465.sh` line 21 now reads the tracked copy `tt-project/t1438/pulse1432.py`
  (same sha256 9e990c3c7ff9; commit ebf02004188a). The post that was running kept the old file, so the
  pulse rows (RULE.txt line 2) of the three 4-forward clips are MISSING until
  `bash tt-project/t1465/post1465.sh flashs41` runs once more (other steps skip). Run it only when no
  other post of mine runs (`post-s41`, `postall`): check `pgrep -af post1465.sh` shows none of mine.
- VBench of the three 4-forward clips: list `/home/smarton/fasth3/data/t1465/post/vb/s41.list`
  (subject, background, imaging). `fasth3-score --list` exited 75, route none (Beanfield hosts rc 255,
  exabox connection down; nothing scored on blx04). Restart when
  `tt-project/harness/bin/fasth3-score-bean up` passes, under a new detach name:
  `ttp detach vbs41b --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1465/post/vb/s41.list`
- Chain s42 (tracking shot, port at 4 and 6 forwards, seeds 44/42/43): blx04 job 999, submitted
  23:02:43 PST, in line. Behind it o61 (arm O tracking shot seeds 42/43) and m1 (host-mix pair), all
  started by `seq1465b`; their CPU posts by `postall` (writes post-s42.done, post-o61.done, post-m1.done).
- Not yet done on flashs41: looking at the sheets `post/crops/ex4s-n243-e-s4?-*-S4hS6A6A4*.jpg` and the
  difference videos, then judging RULE.txt lines 1-7 and 9 against served (beside S6 and A4 of task
  1445), then the note `ROWS flash port 4 forwards`. Seconds are read (section of 23:05 PST above).
- Next wake: `test -e tt-project/t1465/post-s41.done`; then the steps above in that order.

## State at 12-07 23:21 PST (run 5503)
- DONE: pulse rows of flashs41 (rerun `post-s41b`, rc 0); the look at the stream sheets and frames of seeds 44/42/43
  (three readers, frames in `/home/smarton/fasth3/data/t1465/post/look/s4?/`); note `ROWS flash port 4 forwards` posted
  in 3 parts (texts `/home/smarton/fasth3/data/t1465/post/notes/port4-{1,2,3}.txt`). Obligation o569: progress recorded.
- Verdict of S4 (port, 4 forwards, head ddc859a8060c, job 995) against served, 3-seed means: lines 1, 3, 4, 5 and the
  stream part of 8 hold; 2 (pulse 0.109 against 0.102), 6 (2.1-2.6 grey levels darker at frames 8/24/120) and 7 (last
  frame 33.6 dB against 35.9 dB) miss; 9: softer first frames (eyes in frames 1-4, a half-transparent hand on s42).
  Lines 6 and 7 miss the same way on A4 and S6 (task 1445): Flash's weights, not the port. By eye the darkening and the
  last frame are not seen. Seconds 11.46-11.54 s, gap to 8.0 s 3.46 s.
- NOT DONE: VBench of the S4 clips (route down at this time: both Beanfield hosts rc 255; when
  `tt-project/harness/bin/fasth3-score-bean up` passes:
  `ttp detach vbs41b --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1465/post/vb/s41.list`).
- LIVE (run 5488's detached jobs, do not stop): `seq1465b` (chains s42 -> o61 -> m1; blx04 job 999 = s42 running since
  about 12-07 23:21 PST) and `postall` (writes `tt-project/t1465/post-s42.done`, `post-o61.done`, `post-m1.done`).
- NEXT, in this order as each `.done` file appears:
  1) s42: read `/home/smarton/fasth3/data/t1465/post/PAN.txt` (port's own tracking shot at 4 and 6 forwards, line 8 on
     three seeds), look at the tracking-shot sheets `post/crops/mos-n243-t-s4?-*` first, post a third part to the pan read.
  2) o61: VBench list of the tracking-shot clips S6 and O6 at seeds 42/43 (subject, background, imaging), bg-stability S
     against O (as `tt-project/t1445/final1445.sh` lines 51-57), look first, note `ROWS flash vbench port O`.
  3) m1: `bash tt-project/t1465/postm1465.sh` output in `/home/smarton/fasth3/data/t1465/postm/`, note
     `ROWS hyperflow host mix` (beside task 1420's CPU reference rows).
  4) Clean-up at the end: lossless frames under `/home/smarton/fasth3/data/t1465/out/`, the reflinked caches under
     `port/` and `served/`; post `du -sh`. Receipt on o569 once all three notes exist.

## State at 12-07 23:59 PST (run 5515, after its 3rd compaction)

Done in this run:
- `ROWS flash pan 3 seeds` part 3/3 posted 23:54 PST (`/home/smarton/fasth3/data/t1465/post/notes/pan3c.txt`, 1,110 bytes, 10 over the limit; not re-posted). The pan note is complete.
- Host mix, chain m2: blx04 job 008 completed 23:56 PST, exit 0, all 6 clips under `/home/smarton/fasth3/data/t1465/out/flashm1/` (P1, P2, P3, each arm D and `-hm`). The driver's trace release at a frame-count change fixed job 005's audio shape error. Jobs used: 7 of 8.
- o569 progress recorded 23:54 PST (next due by 01:50 PST 12-08).

Open:
1. Host-mix post (`postm1465.sh flashm1`, run by `m2-1465.sh`): its noise step failed (`FAILED noise P1`): line 46 calls system `python3 -I hostmix1465.py noise`, which has no numpy. Fix: project python there (and at line 74, the verdict step); rerun the post (it skips what exists); then read `postm/VERDICT-P1.txt`, `PAIR-P1.txt`, `PAIR-P3.txt`, `CRISP-P1.txt`, `ref/ROWS-ref.txt`, open `postm/crops/P1-*.jpg`, post `ROWS hyperflow host mix` (under 1,100 characters).
2. S against O, seeds 42/43: bg-stability detached as `bgsvo` (rc 0 at 23:58 PST): read `/home/smarton/fasth3/data/t1465/post/BG-SvO.txt`. VBench: list `/home/smarton/fasth3/data/t1465/post/vb/o61.list` (7 rows) is ready but `fasth3-score --list` ended rc 75, route none (both Beanfield hosts rc 255, exabox connection down). Wait check: `tt-project/harness/bin/fasth3-score-bean up` (75 while down). Then `ttp detach vbo61b --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1465/post/vb/o61.list`, and post `ROWS flash vbench port O`.
3. Hand-off: result.json in the run folder with the chat `message`, `cells`, `no_push`; clean-up of frames and caches only once every row is written.

## State at 12-08 00:06 PST (run 5515, after its 4th compaction)

Done since the last state:
- `ROWS hyperflow host mix` POSTED in two parts at 00:01 PST (`/home/smarton/fasth3/data/t1465/postm/notes/hm1.txt`, `hm2.txt`).
  Verdicts: stream pair P1 NOT VISIBLE (largest luma move 0.18 grey levels against 0.5; last frame 35.99 against
  35.93 dB); against task 1420's CPU reference P2 NO CLOSER by the rule (PSNR +0.32 dB against the 0.5 line).
  Not a landing candidate. Post outputs under `/home/smarton/fasth3/data/t1465/postm/` (VERDICT-P1, PAIR-P1/2/3,
  NOISE-P1/2/3, CRISP-P1, ref/ROWS-ref.txt, ref/more.txt, ref/first.txt, crops/, clips/, look/).
- The post's python fix (lines 46 and 74 of postm1465.sh run hostmix1465.py under the project python): 4a314228eb03.
- S against O on the final head, background stability (`/home/smarton/fasth3/data/t1465/post/BG-SvO.txt`, base O,
  arm S): seed 42 ratio_own 1.337 (counts yes, iou 0.71), seed 43 1.039 (iou 0.99). Seed 44 on record (task 1445's
  head 10155687b2b4): 0.893. Three-seed mean 1.09. Seed 42 is over the rule's 1.10. Looked at
  `post/look/svo-s42-OS.jpg`, `svo-s42-swim.jpg`, `svo-s42-S-strip.jpg`: at seed 42 S and O are different scenes
  from the same noise; no smear, doubling or slide by eye in either.

Open:
1. `ROWS flash vbench port O`: post the interim part (background rows, rule reading, VBench O at 42/43 not known).
2. VBench of `/home/smarton/fasth3/data/t1465/post/vb/o61.list` (7 rows): NO scoring route at 00:04 PST
   (`fasth3-score-bean up` rc 75; `fasth3-exabox-conn up` rc 1, tunnel down). When one is up:
   `ttp detach vbo61b --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1465/post/vb/o61.list`,
   then the O-per-seed and S-minus-O table (rule: 3-seed mean of S minus O at least -0.004 on each dimension and no
   background-stability row over 1.10) and the last part of the note.
3. Clean-up (frames under out/*/frames, caches under port/ and served/), `du -sh`, `tp-commit --check`.
4. o569: progress due by about 01:50 PST; receipt only when the vbench-port-O note is complete.
5. result.json of this run: `waiting` on the scoring route, standard wake.

## Hand-off of run 5515 (12-08 00:12 PST): `waiting` on a scoring route

Done in this run after the state above: `ROWS flash vbench port O` part 1 of 2 POSTED at 00:08 PST
(`/home/smarton/fasth3/data/t1465/post/notes/vbo1.txt`, 1,095 characters); frames and caches deleted
(`/home/smarton/fasth3/data/t1465` is 4.2 G: post/, postm/, raw clips, three source trees); o569 progress recorded
at 00:09 PST. All five cells have rows. No job or process of mine runs.

The wait: `fasth3-score-bean up` or `fasth3-exabox-conn up` (either one, exit 0).

Next step on a wake (in this order):
1. Light wake, one command, then hand off `waiting` on the probe it prints, `wake_tier` standard:
   `ttp detach vbo61b --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1465/post/vb/o61.list`
   (7 rows; scored clips are skipped, so a rerun resumes; exit 75 = no route again: wait on the same probe.)
2. Standard wake: `python3 -I tt-project/t1465/vbo1465.py` (exit 3 while a row is missing) prints O per seed,
   S minus O per seed and as a 3-seed mean, the rule line and the S4 stream rows beside S6, A6 and served.
   The rule's background part already misses (seed 42 swim ratio 1.337 over 1.10).
   Post `ROWS flash vbench port O` part 2 of 2 (under 1,100 characters, ends `[Authored by AI]`): the table and one
   sentence on whether seed 44's background drop (-0.0131) was noise. Say that seed 44's S is on task 1445's head.
   Then `ttp obligation receipt o569 "<the five notes and their times>"`, and the final hand-off `done` with the
   chat `message` of run 5515's result.json brought up to date (its "Not known" paragraph), `cells`, `no_push`.
3. Ledger entry 8076 (data folder) expires 12-10 17:55 PST; close it at the final hand-off if the folder is removed.

## Final state, run 5604 (12-08 05:45 PST): done

- A scoring route came up; `fasth3-score --list` scored the 7 clips of `o61.list` on yyz2-d26u02 (7 scored, 0 failed,
  222 s). Table: `/home/smarton/fasth3/data/t1465/post/vb/ROWS-flash-vbench-port-O.txt` (copy in `tables/`).
- `ROWS flash vbench port O` part 2 of 2 POSTED about 05:36 PST (`tables/notes/vbo2.txt`, 1,095 characters).
- Result, tracking shot, port at 6 forwards, S minus O (subject / background / imaging):
  seed 44 +0.0019 / -0.0131 / +0.0258 (S on task 1445's head), seed 42 -0.0010 / -0.0139 / +0.0080,
  seed 43 +0.0027 / -0.0029 / +0.0051; 3-seed mean +0.0012 / -0.0100 / +0.0130; swim ratio 0.893 / 1.337 / 1.039.
  Rule fixed before the clips (mean at least -0.004 each, no ratio over 1.10): MISS on both parts, background only.
  Seed 44 was not a one-off. Not shown to be the speed defaults: S at seed 42 on task 1445's head (10155687b2b4)
  scored background 0.9282, level with O's 0.9287; on the final head 0.9148. By eye (stills at frames 40, 120, 200,
  `post/look/svo-s42-OS.jpg`, `svo-s43-OS.jpg`): no smear, doubling, slide or seam in S or O.
- Stream request, 4 forwards minus served 8-step: s44 -0.0015 / -0.0021 / -0.0013, s42 +0.0015 / +0.0008 / -0.0017,
  s43 +0.0010 / -0.0020 / -0.0001; mean +0.0004 / -0.0011 / -0.0010: first pass not worse.
- Clean-up: the three exported source trees (port/, served/) removed; the data folder is 3.5 G (raw clips, post/,
  postm/). Ledger entry 8076 stays open to its expiry (12-10 17:55 PST): the folder holds the clips and sheets the
  notes cite. The text tables and the posted notes are copied to `tt-project/t1465/tables/`.
- o569 receipt recorded. No job or process of mine runs. Nothing is left to do in this task; the proposal to settle
  the background miss (two more seeds, S and O, on the landed head) is a follow-up for the coordinator.
