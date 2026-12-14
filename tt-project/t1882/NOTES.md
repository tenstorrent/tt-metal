# Task 1882: Flash with NVIDIA's Sol schedule (edge blocks dense), arms A, B, C

State at 03:48 PST 12-14 (run 7337, 3rd compaction):
- Done: DUE note and the note to ltx-rt-mac (reply id e507442db34a726d); reads of the kit (t1847 driver and job
  script, t1868 r1.sh and watch.sh, t1581 edge-block patch); design of the port (below).
- Not yet: driver files, staging on the box, jobs, RULE.txt, reads.

Box: yyz2-d30u08 (weights, tree-bd5ff4ccf50e and build a29b7b89691c are there; kit of task 1847 in
/mnt/raid/smarton/fasth3-d30u08/t1847). Tree run: bd5ff4ccf50e (origin/ltx-rt is cfce12888e58, one commit
later, which touches only the Flash 4-forward sheet-job path).

Design of the port (driver only, no tree change):
- drive1882.py = t1847's drive1847.py plus: T1882_EDGE_LAST=2 keeps the last two blocks dense beside the
  tree's first H3_SOL_DENSE_LAYERS=2 (task 1581's loop); per forward the list of blocks whose attention is
  not armed is logged and recorded; -d0 = arm (forwards 1-2 dense by H3_SOL_DENSE_STEPS=2, the rest sparse),
  -d<forwards-1> = dense twin (H3_SOL_DENSE_JOB=1); for a 4-forward arm clip the Flash rule of commit
  fd342a5f7f68 (4 forwards = all dense) is lifted in the driver; arm C = -d0-r (two-thirds first forward,
  H3_SOL_COUNT_LOWRES=1 so the full-res stage starts at schedule step 1).
- job1882.sh = job1847.sh with the gates for these keys; r1882.sh = t1868's r1.sh; watch.sh copied.
- Cases: text = st1 (243 frames), first + last = kit case `ex4` in mode e with the plain 1215-character prompt
  (not the sheet prompt; message id 5289 holds).
- Jobs in order: A text, B text, C text, B first + last, A first + last; one label, so finished clips are shared.

Next step: write the files in tt-project/t1882/, stage on the box under /mnt/raid/smarton/fasth3-d30u08/t1882,
ledger entry, device-lint, send A text with BROKER_BOX_QUIET=1 (state dir /home/smarton/fasth3/data/t1882/broker).
Write RULE.txt under /home/smarton/fasth3/private/flash-sol/nvidia-schedule/ before any clip is opened.

## State 03:58 PST (after the 4th compaction)
- Done: `drive1882.py` (task 1847's driver + 11 edits marked `task 1882`; compiles). Switch `T1882_EDGE_LAST=2`:
  the request wrapper keeps blocks 0, 1, 45, 46 without a request; per forward a `T1882 forward:` line; per clip
  `T1882 edge <name>: ... ok=True`; 4-forward arm clips lift Flash's all-dense rule (`_LIFT4`); `-r` arm clips set
  `H3_SOL_COUNT_LOWRES=1`.
- Update 03:55 PST (coordinator): bind identities per clip (tree commit, build, sha256 of the driver patch, job keys,
  clip sha256 + sidecar, start-noise hash, block map 0,1,48,49 -> 0,1,45,46 from the log; sink = prefix); keep the
  broker's `pre-job:` line with the seconds rows.
- Next: `job1882.sh` (patched copy of job1847.sh: P=$T/t1882, tree stays $T/t1847/tree-bd5ff4ccf50e, env file
  `tasks/nvsched-bd5ff4ccf50e-a29b7b89691c.env`, swant `1:1|1:1.25|1:2|1:2|1:2`, mark ARM-nvsched, post-checks
  `dense_steps=2, dense_layers=2`, `dense blocks [0, 1, 45, 46]`, `T1882 edge ... ok=True`), `r1882.sh`, watch.sh,
  cases1882.json, job.env; stage under /mnt/raid/smarton/fasth3-d30u08/t1882; ledger entry; device-lint; send
  A text, B text, C text, B first + last, A first + last with BROKER_BOX_QUIET=1 in a detached chain.
- Plans (label t1882nv-served; one warm token per kind, the `-d0` clip):
  A text `wst1s-n243-f6-t-s42-d0,st1s-n243-f6-t-s42-d5,st1s-n243-f6-t-s42-d0,(s43, s44 the same)`;
  B text f4 with `-d3` (4-step dense) and `-d0`; C text the same with `-r`; first + last: scene ex4s, mode e.
- RULE.txt is written before any clip is opened.

## State 04:04 PST 12-14 (after the 5th compaction)

- Kit staged and checked on yyz2-d30u08 under /mnt/raid/smarton/fasth3-d30u08/t1882/ (ledger entry 10359, ends
  2026-12-21): drive1882.py (sha256 610210d7204563f47e3d1710f7ba883dc60f3c465a6b7476dd2e0fd3745c77eb), job1882.sh
  (sha256 bd8406e30b1c133e2fcdbcd28c513d4431804a026741593cda0d67b782242031), r1882.sh, watch.sh, cases1882.json,
  job.env, tasks/nvsched-bd5ff4ccf50e-a29b7b89691c.env. Copies of all in tt-project/t1882/box/.
- Tree run: /mnt/raid/smarton/fasth3-d30u08/t1847/tree-bd5ff4ccf50e (COMMIT bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae),
  build a29b7b89691c. origin/ltx-rt is one commit later (cfce12888e58, only the Flash 4-forward sheet-job path).
- Chain launched 04:03 PST: `ttp detach chain1882 ... -- bash tt-project/t1882/chain1882.sh` (pid 1865136), log
  tt-project/state/runs/7337/chain1882.log, rc file .../chain1882.rc. Order: atext, btext, ctext, bfl, afl. A job that
  ends rc 7 or 75 is sent again as <name>b, then <name>c. Labels: t1882at-served, t1882bt-served, t1882ct-served,
  t1882bf-served, t1882af-served. Outputs on the box: t1882/out/<label>/ (mp4, json records, noise/), job logs
  t1882/jobs/<name>.log|.rc|.clk|.clips and t1882/jobs/<name>/flash.log.
- Plans: warm arm clip `w<scene>s-n243-f<N>-<mode>-s42-d0[-r]`, then per seed 42-44 the dense twin `-d<N-1>[-r]` and the
  arm `-d0[-r]`. C's twin is 4 dense forwards with the two-thirds first forward; the plain 4-step dense reference is
  B's twin (same box).
- Box choice: yyz2-d30u08 (weights, tree and kit are there). yyz2-c21u08: see below.

### Next steps

1. RULE.txt under /home/smarton/fasth3/private/flash-sol/nvidia-schedule/ before any clip is opened.
2. `ttp obligation progress o930`.
3. When atext ends: in jobs/atext/flash.log check `T1736 sol request ... dense blocks [0, 1, 45, 46] (tree asked 2)`,
   `T1882 forward:` lines, `T1882 edge ... ok=True`, `T1762 tail ... ok=True`, the tree's `attention: Sol-Attn` line
   (sink), the broker record's `pre-job:` line, jobs/atext.clk and .clips (load, chip clock). Then seconds and the
   `FIRST flash nvidia sched:` note.
4. Fetch clips, records, noise to /home/smarton/fasth3/data/flash-sol/nvidia-schedule/ (timeout on each copy);
   reads on blx04 through fasth3-cpu; table and pairs under /home/smarton/fasth3/private/flash-sol/nvidia-schedule/.
5. One `ROWS flash nvidia sched:` note per arm, each also `ttp note --reply e507442db34a726d`.
6. If the chain still runs near 05:03 PST or the 8th compaction: hand off `waiting`, retry_when
   `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7337/chain1882.rc`.

## State at 04:19 PST 12-14 (run 7337, after the 7th compaction)

- Chain `chain1882.sh` (detached, log `tt-project/state/runs/7337/chain1882.log`, rc file `chain1882.rc` beside it):
  atext broker job 158 (04:04-04:08 PST, rc 0, 162 s), btext job 160 (rc 0, 154 s), ctext job 162 (rc 0, 153 s),
  bfl job 164 sent 04:16:53 PST, afl follows. Box yyz2-d30u08 for every job (yyz2-c21u08 not used: another owner's
  job ran there, tree and kit not staged, a twin-match clip would cost more than the two jobs it could take).
- A text proof lines (box `t1882/jobs/atext/flash.log`): `T1736 sol request: tau 1.25, 47 blocks, dense blocks
  [0, 1, 45, 46]` x7; `T1882 forward: dense=False, 4 of 47 blocks hold no request: [0, 1, 45, 46]` x16;
  `T1882 edge ... sparse forwards 4 ... ok=True` on arm clips, `sparse forwards 0` on twins; `T1762 tail ... dense
  flags [True, True, False, False, False, False]`; `attention: Sol-Attn (tau 1.25, dense steps 2, dense layers 2,
  ... sink 910)`. Rows of A text are not clean: load 9.45 at the clips (gate did not get under 8), chip clock rose
  from 32x800 at the start to 1206-1350 MHz.
- RULE.txt written 04:08 PST before any clip was opened: `/home/smarton/fasth3/private/flash-sol/nvidia-schedule/RULE.txt`.
- Fetch: `fetch1882.sh` detached (log `tt-project/state/runs/7337/fetch1882.log`, rc `fetch1882.rc`): records, job
  logs, box sha256 list (`box-sha256.txt`) and raw clips to `/home/smarton/fasth3/data/flash-sol/nvidia-schedule/
  <label>/` (labels t1882at-served, t1882bt-served, t1882ct-served, t1882bf-served, t1882af-served). The route is slow.
- Next: seconds rows from `<label>/results.jsonl` (arm `-d0` beside twin `-d5` / `-d3`); check B and C proof lines
  (B: lift4=True, flags [True, True, False, False]; C: count_lowres=1); `pre-job:` lines in
  `/var/log/tt-device-broker/2026-12-14_*_<id>.log` on the box; FIRST note; crf 23 encodes and the reads (RULE.txt
  names every tool); ROWS notes per arm, each also `ttp note --reply e507442db34a726d`; result.json.

## State at 04:40 PST 12-14 (run 7337, handed off waiting on the reads runner)

Done:
- All five device jobs on yyz2-d30u08, rc 0: atext broker job 158, btext 160, ctext 162, bfl 164, afl 165. Clock at
  start 32x800 on all; no `pre-job:` line in the broker's records; host load 9-18 (rows not clean). Chain ended 04:26 PST.
- Clips fetched (fetch ended 04:35 PST, 48 clips) to /home/smarton/fasth3/data/flash-sol/nvidia-schedule/; every local
  clip sha256 matches box-sha256.txt (IDENTITY.tsv, 35 rows at 04:36 PST: re-run compose for all 48).
- Seconds (mean of 3 seeds): A text 10.96 (twin 13.90), B text 8.31 (twin 9.82), C text 7.12 (twin with the same
  two-thirds first forward 8.63). Sparse forward 1.31 s, dense 2.04 s, low-res 0.65 s. First + last seconds are in
  TABLE.md section (a) (secs1882.json has all five labels).
- Flicker read: A text and B text (reads/<label>/flick.txt). A text: 1.77-2.05x of 6-step dense, 1.12-1.47x of
  4-step dense (still in both). B text: 2.26-3.53x of 6-step dense, 1.96-2.41x of 4-step dense; above Console on
  every seed and both measures.
- Notes sent: DUE; FIRST (seconds, about 04:23 PST); `FIRST flash nvidia sched flicker:` (04:38 PST);
  `ROWS flash nvidia sched: A-text` (04:38 PST) and its copy to ltx-rt-mac, note id 6ee966c6fcbe0cb2.
  Texts as sent: tt-project/t1882/sent/.
- Obligation o930: progress sent 04:04 and 04:23 PST; no receipt yet.

Running detached: reads1882 (pid 3795381; log tt-project/state/runs/7337/reads1882.log, rc reads1882.rc): flick1882.sh
then look1882.sh per label, in the order at, bt, ct, bf, af; about 10 min a label; expected end about 05:15 PST.

Exact next step (the wake):
1. `tail -n 12 tt-project/state/runs/7337/reads1882.log`: every label must show flick rc 0 and look rc 0. A label
   with another rc: read the last lines of its reads/<label>/*.err, fix flick1882.sh / look1882.sh (first + last
   windows and C's own-twin path were untested) and run that script for the label through fasth3-cpu.
2. `python3 -I tt-project/t1882/compose1882.py` writes P/TABLE.md, P/MESSAGE.md, P/IDENTITY.tsv, P/notes/<cell>.txt
   (P = /home/smarton/fasth3/private/flash-sol/nvidia-schedule). Read TABLE.md sections (a)-(c) narrowly.
3. Look at one sheet, one crops picture and one pair per first + last arm (P/sheets, P/crops, P/pairs) before the
   verdict words go out: where the rule says "swim one would see: check the pair", the pair decides.
4. Send one `ROWS flash nvidia sched: <cell>` note for B-text, C-text, B-fl, A-fl with `ttp note` and the same text
   with `ttp note --reply e507442db34a726d` (at most 1000 characters, time from `TZ=America/Los_Angeles date`, ending
   `[Authored by AI]`, print the exit code). Write them by hand in the form of sent/rows-A-text.txt: compose's
   notes/<cell>.txt drop the tree, the blocks and tau when they shorten. Each names the box, the broker job, tree
   bd5ff4ccf50e with the clause on tip cfce12888e58, the keys, the blocks check, seconds, clean: no, both flicker
   scales, Console yes / no, background.
5. `ttp obligation progress o930` then, once TABLE.md is checked, `ttp obligation receipt o930 "<paths, note ids>"`.
6. result.json: status done; `message` from MESSAGE.md (check its figures against TABLE.md); cells A-text, B-text,
   C-text, B-fl, A-fl, reads, clips-kept, note-to-ltx-rt-mac; no_push; say VBench was not run (first pass PSNR / PCC
   and the pair look only), what changed for order o931, why yyz2-c21u08 was not used (see above), and the
   follow-up list. `tt-project/harness/bin/tp-commit --check` must list none of ours.

## State at 05:15 PST 12-14 (run 7372, the hand-off run)

Done since the last state:
- reads1882 ended, every label flick rc 0 and look rc 0; compose1882.py wrote TABLE.md (sections a-d), MESSAGE.md,
  IDENTITY.tsv (35 clips: 5 warm, 15 dense twins, 15 arm clips; the "48 clips" above was a wrong count) and notes/.
- TABLE.md checked: seconds of B-text, C-text and A-fl against results.jsonl; one flicker cell against
  reads/t1882bt-served/f1-s42-R4.txt (2.05 still in both, 2.17 own stillest).
- Looked at (stills only, a pair cannot be played here): sheets bf-s42, af-s42, bt-s44, ct-s42, at-s42; crops bf-s42,
  af-s42; frame-difference stills in P/look/ (x8 gain, frames 100-102, twin left, arm right) for at-s42, bt-s44,
  ct-s42, ct-s43, bf-s43, af-s42. B-text and C-text: the arm's still background changes between frames over the whole
  picture, the twin's only where something moves. A-text: mildly more on the arm side. B-fl, A-fl: quiet on both sides.
- ROWS notes sent about 05:10 PST with copies to ltx-rt-mac (each rc 0): B-text cf36df32c801123b, C-text
  dd6c9b27f9daac24, B-fl cd277e83c9918f3b, A-fl e9b0820a83e5670d (A-text 6ee966c6fcbe0cb2 earlier). Texts: sent/.
- Box hours were recorded per job at 04:08-04:26 PST (164, 154, 153, 155, 174 s).
- Obligation o930: progress and receipt filed 05:12 PST.

Result in one line: only C-text is under 8.0 s (7.12 s, not clean) and its still-area flicker is 2.2-2.7x of 4-step
dense; B-text 8.31 s (2.0-2.4x); B first + last 9.05 s (1.22-1.34x); A first + last 12.08 s holds 6-step dense's
flicker (1.00-1.07x); A-text 10.96 s (1.77-2.05x of 6-step dense).

Left: nothing but result.json of run 7372 (status done, no_push).

## State at 05:25 PST 12-14 (run 7376: the fix after ltx-rt-mac's review, note b7ca10d916281263)

No device job, no render, no figure moved. What the review found: the earlier table (b) and the ROWS notes printed the
strict set's block counts in brackets beside the joint set's ratios. The three sets are different things
(reads/<label>/f1-s<seed>-<R6|R4|twin>.json, clips.arm):
- joint (`both`): the 754 blocks (20 % of 3,772; outer ring left out) lowest by max(motion_ref, motion_arm);
- strict: blocks in the reference's own stillest 20 % and in the arm's own stillest 20 % (count differs per pair);
- own: each clip on its own stillest 754 blocks.

Done:
- compose1882.py: table (b) is one row per cell, seed and reference with joint [754], strict [count] and own [754 each]
  as separate figures, for all five cells; Console / F2 / pulse moved to a table of their own; summary lines, MESSAGE.md
  and notes/ label every figure with its set. A-text strict equals ltx-rt-mac's figures (1.877 / 1.933 / 2.303 on
  601 / 580 / 546 against 6-step dense; 1.509 / 1.173 / 1.344 on 419 / 410 / 485 against 4-step dense).
- Sound: look1882.sh makes a second pair file <pair>-arm-sound.mp4 (the pair's picture by stream copy, the arm's
  sound); pairsound1882.sh made the 15 of them through fasth3-cpu (rc 0). Checked on two pairs: its sound is the arm
  clip's, the first pair's is the dense clip's, the picture stream is the same. The page says no sound measure of the
  arms was made.
- The page records what ltx-rt-mac's review covered: frames 0 / 8 / 24 / 60 / 120 / 240 of seeds 42-44, not full-rate
  swim or sound.
- Notes 05:23 PST, each rc 0 (texts: sent/reply-review.txt, sent/rows-fix-1.txt, sent/rows-fix-2.txt, written by
  rowsfix1882.py): reply to the review 90ce051edb2a17d9; corrected ROWS A-text + B-text as a note and as copy
  07185b9b325cc10a; corrected ROWS C-text + B-fl + A-fl as a note and as copy fe4777bf4df52d9f.
- ltx-rt-mac's decision so far (its note): six-forward dense stays the default, Fast a provisional opt-in, voice jobs
  excluded; the same acceptance packet is completed, no second capture set.
- Order o932 (the hang of 33060df8d39f with h3-fast-r2v): does not touch this task. Its device jobs ended at
  04:26 PST, yyz2-d30u08 holds no job of this task, nothing was changed for it.

Corrected ratios arm / dense, seeds 42 / 43 / 44 (joint [754 blocks]; strict [its blocks]):
- A-text  vs 6-step: 1.80 / 1.77 / 2.05; 1.88 / 1.93 / 2.30 [601 / 580 / 546]. vs 4-step: 1.47 / 1.12 / 1.29; 1.51 / 1.17 / 1.34 [419 / 410 / 485].
- B-text  vs 6-step: 2.26 / 2.96 / 3.53; 2.58 / 3.73 / 4.11 [392 / 385 / 415]. vs 4-step: 2.05 / 1.96 / 2.41; 2.10 / 2.08 / 2.52 [654 / 627 / 641].
- C-text  vs 6-step: 3.04 / 4.05 / 3.27; 3.80 / 5.21 / 4.13 [376 / 391 / 394]. vs 4-step: 2.44 / 2.72 / 2.18; 2.77 / 3.07 / 2.36 [404 / 399 / 494].
- B-fl    vs 6-step: 1.53 / 1.73 / 1.58; 1.65 / 1.82 / 1.68 [516 / 538 / 518]. vs 4-step: 1.22 / 1.34 / 1.32; 1.23 / 1.39 / 1.35 [591 / 577 / 588].
- A-fl    vs 6-step: 1.00 / 1.07 / 1.03; 1.09 / 1.09 / 1.07 [512 / 518 / 518]. vs 4-step: 0.76 / 0.87 / 0.85; 0.72 / 0.89 / 0.85 [504 / 497 / 492].

Left: result.json of run 7376 (status done, no_push).
