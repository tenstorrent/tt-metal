# Task 1762: Flash sparse arm (forward 1 dense, 2-6 sparse, tau 1.25) against stock, still-camera text and first+last

Run 6973 started 07:04 PST 2026-12-13. no_push (measure and read only). Results: /home/smarton/fasth3/private/flash-still/
(RULE.txt, TABLE.md, pairs, frame sheets); large files /home/smarton/fasth3/data/flash-still/.

## State (07:30 PST 12-13)
- RULE.txt written 07:2x PST before any clip (sha256 51aa387c64ab96a4...), copy here. Never rewrite; dated blocks only.
- Box: yyz2-d35u02 is held by Quad's soak (ledger 9894) -> jobs go to yyz2-c21u08 under its shared lock
  (coordinator update 07:15 PST agrees). T=/mnt/raid/smarton/fasth3-c21u08.
- Updates applied: 07:15 PST (msg 5296: block 2 of RULE.txt; frame sheets at 8/60/120/180/240; nothing to the
  serving project; end with `REST flash:`), order o749 (no ex4 prompt; first+last gap from the 77824 row 14.6-15.1 s).
- Obligation o749 due 10:30 PST: `ttp obligation progress o749` every 2 h, `receipt` when the rows are out.

## Step 1: record read (cells fl-s42, fl-s43, fl-s44 are a record read, no new render)
Task 1736, tree a03c58046a92, yyz2-d35u02, hedgehog pictures + short prompt, bucket 77824 (latent 74592 rows + picture
rows; serving pads every 2048). Text pads to 73728: job log "packed sequence 73475 -> bucket 73728, 0 condition rows"
(/home/smarton/fasth3/data/t1739/outC/t1739hf-served/run.log:169); first+last adds the two pictures' condition rows.
P=/home/smarton/fasth3/data/flash-sol/post, F=/home/smarton/fasth3/private/flash-sol. Seeds 42 / 43 / 44, arm | stock:
- seconds (call): 11.39 / 11.42 / 11.75 | 14.93 / 14.63 / 15.06 -> 3.2-3.5 s faster. HOLDS line 1.
- still area (static_frac): 0.672 / 0.685 / 0.630 | 0.702 / 0.715 / 0.710 (valid, far over 10%).
- background ratio_own 1.033 / 1.040 / 0.865 -> HOLDS (<= 1.10). ratio_mean 1.189 / 1.26 / 1.453, mask_iou 0.947/0.949/0.888.
- flicker crf 23, sign text: 0.179 / 0.216 / 0.192 | 0.107 / 0.112 / 0.113; leaves 0.223 / 0.263 / 0.230 | 0.100 / 0.147 / 0.137
  -> MISS line 3 on 3 of 3 (1.6-2.2 x stock). Console as delivered: text 0.20/0.20/0.23, leaves 0.18/0.21/0.19.
- luma at 0/8/24/120: within 0.6 grey levels of stock; one read over (frame 24 seed 42, 0.3 darker vs 0.2 allowed).
- sharpness beside line 4: fur detail f8 1.88/1.82/1.66 | 2.08/2.03/1.81; f24 1.80/1.80/1.81 | 1.94/1.95/1.85 (lower 3 of 3).
- VBench (crf 17): imaging level; motion smoothness lower by ~0.0003 on 3 of 3; background lower by 0.0027 on s44;
  subject lower by 0.0031 on s42. Spread not yet measured.
- stage split arm s42: text enc 0.02 | pic enc 0.16 | set-up 0.75 | 6 fwd 8.95 (first 2.22, then 1.49 each) |
  audio dec 0.06 | video dec 1.39 | call 11.39 (rest 0.06). Stock s42: 0.40 | 0.16 | 0.09 | 12.76 (2.127 each) | 0.06 | 1.38 | 14.93.
- Files: P/RULE-fl1736-sol5d1-vs-fl1736-stock-ex4s-n243-f6-e.txt, P/eq23/EQ-sol5d1.txt, P/after-rows-f.txt,
  F/rows/FL-VBENCH-D-and-S.txt, clips /home/smarton/fasth3/data/flash-sol/out/fl1736-{sol5d1,stock}/.

## Next step (exact)
1. Text job kit in this folder: cases1762.json (3 still-camera prompts st1-st3), drive1762.py / drive1762c.py and
   job1762.sh / job1762c.sh = marked copies of t1712/drive1712.py, t1739/drive1739c.py, t1712/job1712.sh,
   t1739/job1739c.sh with the scenes added to TOKEN and the cases path; chain1762.sh after t1739/flashc1739.sh.
2. Tree on c21u08: t1757/tree-3dba04a274bc holds b81e9c0ca24f (git says so); else t1712/tree-2714361fe8e8 (lacks it).
3. Pre-submit checks, stage, `ttp detach` the chain, note the box and tree, hand off waiting on the chain if long.
4. Meanwhile on blx04 (fasth3-cpu): frame sheets and dark.py/first.py for the first+last record clips.

## 07:30 PST state (run 6973, after compaction 5)
- cases1762.json written (st1 cafe, st2 library, st3 cat on doorstep; locked-off camera, 438-460 chars).
- Kit design: own folder $T/t1762 on yyz2-c21u08 (T=/mnt/raid/smarton/fasth3-c21u08): job1762.sh (from t1712/job1712.sh),
  job1762c.sh (from t1739/job1739c.sh), drive1762.py, drive1762c.py (TOKEN + text-scene assert take st1-st3),
  tasks/ env files (T1593_TREE=tree-3dba04a274bc, T1700_BUILD=a29b7b89691c; arm adds the four Sol keys),
  tree-3dba04a274bc = hard-link copy of t1757's tree. Plan per arm: wst1s-n243-f6-t-s42 then st1-3 x s42,s43.
- Two subagents started 07:31 PST: (A) builds the kit + chain1762.sh (stage, job, fetch); (B) first+last record work
  on blx04 (frame sheets, dark.py, first.py, Console at crf 23, VBench spread list).
- Next: check A's kit (bash -n, diff), pre-submit checks, `ttp detach` the chain; then text rows.

## State at 08:12 PST 12-13 (run 6973, hand-off `waiting` after the 8th compaction)

Done
- RULE.txt (0c95edb71e63), cases1762.json (8c1e401ef0d3), job kit (f19695a9ab96).
- Box: yyz2-c21u08 (d35u02 is held by Quad's soak; d30u08 would need over 15 min of staging). Ledger entry 9954.
- Tree 3dba04a274bc (holds b81e9c0ca24f) with build a29b7b89691c.
- Detached from run 6973 at 08:06 PST:
  - chain1762: `bash tt-project/t1762/chain1762.sh`; state /home/smarton/fasth3/data/flash-still/chain1762/chain.log,
    job logs /home/smarton/fasth3/data/flash-still/joblogs/, clips to /home/smarton/fasth3/data/flash-still/out/<label>/,
    last line in /home/smarton/fasth3/data/flash-still/CHAIN-DONE (`CHAIN1762 DONE rc=<stock>/<arm>`).
    rc file tt-project/state/runs/6973/chain1762.rc (0 = all 14 clips local; 5 = fetch not whole, start it again; 1 = stopped).
    At 08:10 PST: staging step 1 done, step 2 waits on the box lock behind task 1740's job.
  - vbspread1762: fasth3-score --list /home/smarton/fasth3/data/flash-still/vb/spread-fl.list (stock first+last seed 42:
    crf 17 clip twice = spread A, its crf 23 clip = spread B); logs in vb/logs/.

First+last (cells fl-s42, fl-s43, fl-s44): a record read of task 1736's clips (hedgehog pictures, short prompt, padded 77824;
no new render, the same-noise stock clips are on record). Rows: /home/smarton/fasth3/private/flash-still/rows/fl-table.txt.
- (1) seconds: arm 11.39/11.42/11.75 s, stock 14.93/14.63/15.06 s: 3.2-3.5 s faster. Holds.
- (2) VBench: waits on the spread. Arm below stock: motion 0.0003 on 3 of 3, background 0.0027 on seed 44, subject 0.0031 on seed 42.
- (3) flicker at crf 23 (first.py): sign text stock 0.07/0.07/0.07, arm 0.16/0.21/0.16; leaves stock 0.05/0.12/0.10,
  arm 0.22/0.27/0.22. MISS on 3 of 3 in both windows. Console at crf 23: text 0.15/0.15/0.18, leaves 0.14/0.17/0.15.
- (4) luma: the arm is 0.33-0.55 grey levels brighter than stock at frames 8, 24, 120. Holds. Sharpness level; fur detail lower on 3 of 3.
- (5) sheets /home/smarton/fasth3/private/flash-still/sheets/fl-s4{2,3,4}.jpg: made, NOT yet looked at.
- background row: ratio_own 1.033/1.040/0.865 on still areas of 63-72%. Holds.
- So first+last misses on line 3 on every seed.

Open for the wake
1. Chain result: CHAIN-DONE, chain.log, both job logs; rc 5 = start the chain again; a failed job = last 20 lines and
   first error line; rc 4 or a device-like failure = one urgent note to Quad.
2. Text clips' encode source: the chain fetches only the driver's crf 20 mp4. RULE.txt reads VBench from the crf 17 export
   and flicker from crf 23 re-encodes. See how tt-project/t1736 (eq1736.sh, the `-raw` clips) and t1739/flashc1739.sh made
   crf 17 clips; do the same on the box under `ttp lock --cpu`, or use the crf 20 export for both arms alike and say so in
   a dated block of RULE.txt.
3. Text rows for 6 pairs (st1-st3 x seeds 42, 43): seconds, padded length, stage split (clip JSONs, run.log), host load;
   flicker (tt-project/t1700/flicker1634c.py, on_own_mask); background row (tt-project/t990/bgstab.py --pairs, read only where
   static_frac of both >= 0.10); VBench of 12 clips plus spread A and B on one stock text clip (fasth3-score --list, detached);
   frame sheets (private/flash-still/scripts/sheet.py); pairs with the difference video under each.
4. First+last: look at the sheets; pairs (reuse task 1736's under /home/smarton/fasth3/private/flash-sol/pairs/ if they
   carry the difference video); VBench verdict against the measured spread.
5. TABLE.md; notes `ROWS flash still:` and `REST flash:`; reconcile line; model card line; `ttp obligation receipt o749`.
6. Console clips of the new text prompts: none exist (say so, or make them with a marked copy of t1739/console1739.py).

## State at 08:52 PST (run 6992, after the 3rd compaction)

Done:
- Text device job (yyz2-c21u08): 6 pairs, same noise 6 of 6, padded 73728. Seconds in
  /home/smarton/fasth3/private/flash-still/rows/text-seconds.txt: stock 13.75-14.16 (mean 14.03),
  arm 9.99-10.29 (mean 10.20), saved 3.76-3.92; gap to 8.0 s 1.99-2.29 s. Arm split: text enc 0.16,
  set-up 0.21, forward 1 2.03, forwards 2-6 1.263 each (stock 2.036), audio 0.06, video dec 1.39.
- Text flicker at crf 23 (rows/flicker-text-*.json; rows/post-text.log): st1 s42 stock 0.0192 / arm 0.178
  (x9.3), st1 s43 0.0111 / 0.165 (x14.9): line 3 MISSES on both read so far. st2, st3 pending in post1762.
- Sheets looked at: text-st1-s42, text-st1-s43 (changed scene, no smear / pasted panel / blur / lost
  identity at sheet scale), fl-s42, fl-s43, fl-s44.
- First+last (record of task 1736, padded 77824): rows/fl-table.txt. Timing marks of s42 (clip JSONs under
  /home/smarton/fasth3/data/flash-sol/out/fl1736-{stock,sol5d1}/): arm: text enc 0.02, picture enc 0.16,
  denoise 9.70 = first forward with its set-up 2.22 (dense forward 2.13 + set-up 0.09) + 5 x 1.492,
  audio 0.06, video dec 1.39, gaps 0.07, call 11.39. Stock: text enc 0.40, picture enc 0.16, denoise 12.83 =
  2.20 + 5 x 2.124, audio 0.06, video dec 1.38, call 14.93. The earlier line "set-up 0.75 | 6 forwards 8.95"
  counted the dense first forward as a sparse one: do not use it. Of seed 42's 3.54 s saved, 3.16 s is the
  five forwards and 0.38 s is stock's text encode that the arm had cached.
- scripts/tpic.py (private/flash-still) prints the text flicker, background and VBench rows.
- tt-project/t1762/clean1762.sh removes this task's .yuv frames on yyz2-c21u08 (detached clean1762b,
  log /home/smarton/fasth3/data/flash-still/clean.log). Folder and ledger entry #9954 stay.

Running (rc files in tt-project/state/runs/6992/): post1762 (flicker, bg rows, sheets, pairs; log
rows/post-text.log ends with "POST-TEXT DONE"), vb1762text (VBench of 14 clips, logs
/home/smarton/fasth3/data/flash-still/vb/logs/), clean1762b.

Next:
1. post1762 done: `python3 -I scripts/tpic.py > rows/text-picture.txt`; look at sheets text-st2-*, text-st3-*;
   ffprobe the 9 pairs.
2. vb1762text done: VBench verdict per dimension against spread A and B.
3. TABLE.md, notes `ROWS flash still:` and `REST flash:`, obligation o749 receipt, result.json (message =
   the chat answer; cells record-read, text-still-s42, text-still-s43, fl-s42, fl-s43, fl-s44, stage-split).

## State at 08:57 PST (run 6992, after the 4th compaction)

Done since 08:52 PST:
- /home/smarton/fasth3/private/flash-still/TABLE.md is a DRAFT of 178 lines. Section 4 (gap to 8.0 s, open cuts,
  where the flicker comes from, from task 1736's sweep) is written. Three placeholders are left:
  `PENDING-VERDICT`, `PENDING-TEXT-PICTURE`, `PENDING-FILES`; the "State: DRAFT" line must become final.
- Text flicker at crf 23 (stock / arm on own mask): st1 s42 0.0192 / 0.178 (x9.3), st1 s43 0.0111 / 0.165 (x14.9),
  st2 s42 0.0222 / 0.127 (x5.7), st2 s43 0.0129 / 0.102 (x7.9); st3 read at 08:54-08:55 PST (values in
  rows/flicker-text-st3-s4{2,3}-crf23.json; arm s43 own mask 0.19). Line 3 misses on every pair read.
- Sheets looked at: text-st1-s42, text-st1-s43, text-st2-s42, fl-s42/43/44. Left: text-st2-s43, text-st3-s42,
  text-st3-s43.
- scripts/flickview.sh (private folder) makes pairs/flicker-view-*.mp4 (top stock | arm, bottom each side's change
  from the frame before, luma x32). Detached as flick1762 through tt-project/t1762/flick1762.sh; it starts when
  post1762 ends.
- Reading of task 1736's sweep for the proposal: sparse on forwards 5-6 alone carries most of the flicker excess;
  tau 1.0 halves it and stays over stock. The arm not yet rendered: sparse on forwards 2-4, forwards 5-6 dense
  (needs a "last n forwards dense" switch; estimate 2.3 s saved on text, 1.9 s on first+last).

Jobs: post1762 (export flicker of st3, then bgstab, then 9 pairs), flick1762 (waits on it), vb1762text (3 of 14
clips scored at 08:56 PST). Run folder: tt-project/state/runs/6992 (<name>.rc when done).

Exact next steps:
1. post1762.rc there: `cd /home/smarton/fasth3/private/flash-still && python3 -I scripts/tpic.py > rows/text-picture.txt`;
   look at the three sheets left; ffprobe the 9 pairs and, after flick1762.rc, the 9 flicker views.
2. vb1762text.rc there: rerun tpic.py; text VBench per dimension against spread A and B.
3. Fill the three placeholders of TABLE.md; notes `ROWS flash still:` and `REST flash:`; `ttp obligation receipt o749`.
4. result.json: cells record-read, text-still-s42, text-still-s43, fl-s42, fl-s43, fl-s44, stage-split; message = the
   full answer for the chat; no_push; follow-ups: the 2-4 sparse arm, removal of the t1762 folder on yyz2-c21u08
   (ledger entry 9954). Update o779 (08:42 PST) changed nothing here: say so.

## State at 09:04 PST (run 6992, after the 5th compaction)

Done: post1762 rc 0 (9 pairs, 9 sheets), flick1762 rc 0 (9 flicker views under pairs/, 09:02 PST),
text seconds, text flicker (misses 6 of 6) and background rows (misses 5 of 6) in
/home/smarton/fasth3/private/flash-still/rows/text-picture.txt. Verdict is fixed whatever text VBench says:
no preset on either kind, a proposal (sparse on forwards 2-4 only, 5-6 dense).
Written, with one open marker each: rows/verdict.md (`VB-TEXT`), rows/text-look.md (`FLICKVIEW-LOOK`),
tt-project/t1762/message.txt and summary.txt (`VBTEXT`). scripts/final.py fills TABLE.md from them.
Hand-off pieces here: message.txt, summary.txt, metrics.json, followups.json, waiting.json;
`python3 -I tt-project/t1762/result1762.py $TTP_RUN_DIR <done|waiting>` writes result.json.
Still running: vb1762text (text VBench on yyz2-c31u02, 8 of 28 parts at 09:03 PST; rc file
tt-project/state/runs/6992/vb1762text.rc).
Next: look at one flicker-view frame and fill FLICKVIEW-LOOK; send `ROWS flash still:` and `REST flash:`;
when vb1762text.rc exists: `python3 -I scripts/tpic.py > rows/text-picture.txt`, fill VB-TEXT and VBTEXT,
`python3 -I scripts/final.py`, `ttp obligation receipt o749`, result done. If it still runs: o749 progress
line, hand off waiting with waiting.json.

## State at 09:06 PST (run 6992): waiting on the text VBench rows only

Sent at 09:05 PST: `ROWS flash still:` and `REST flash:` (full, with the verdict and all paths), o749 progress.
TABLE.md is built without the text VBench rows (`python3 -I scripts/final.py --allow-missing`; it now reads
TABLE.draft.md, so it can be run again). FLICKVIEW-LOOK is filled.
vb1762text: fasth3-score moved the 14 clips from yyz2-c31u02 (Quad's status file turned it cpu-only-test, not
usable, 0 clips complete after 1314 s) to yyz2-c21u08 at 09:01 PST and started the 28 parts again; likely end
about 09:45 PST.
On wake (vb1762text.rc exists):
1. `cd /home/smarton/fasth3/private/flash-still && python3 -I scripts/tpic.py > rows/text-picture.txt`
2. read section 3 (arm - stock per dimension against spread A, spread B and stock's seed 42 against 43); fill
   `VB-TEXT` in rows/verdict.md and `VBTEXT` in tt-project/t1762/message.txt and summary.txt
3. `python3 -I scripts/final.py` (State: final)
4. `ttp note "ROWS flash still, text VBench: ..."`, `ttp obligation receipt o749 "<evidence>"` (due 10:30 PST)
5. `python3 -I tt-project/t1762/result1762.py $TTP_RUN_DIR done`, tp-commit, `tp-commit --check`
If the rc is not 0 or rows are missing: say so in the rows (a miss of the read, not of the arm), finish with the
verdict as it stands (flicker and background decide it) and name the unscored clips.

## State at 09:27 PST (run 7002, after the 3rd compaction): dense-tail job of message 5339 is queued

Order of this run: spec `## Update` of 09:01 PST (message id 5339, point 2): the 2-6 arm with the last forward dense
(T1, sparse on 2-5) and with the last two dense (T2, sparse on 2-4), on the cafe prompt (st1) seeds 42 and 43 and
first+last seed 42 (case ex4 of task 1736's clips), same noise, seconds and still-area flicker at equal encode beside
stock and Console; `candidate: T1|T2` or `neither holds: forwards <n> carry the flicker`.

Done in this run:
- RULE.txt block 4 (the rule, written before any new clip; tp-commit 842863622f9a).
- Notes sent: `RATE: flash dense-tail` (09:16 PST), `BOX: flash dense-tail yyz2-c21u08` (09:24 PST); o749 progress line.
- Kit (tp-commit 45a70f5a2a32): mk1762t.py makes drive1762t.py (token ending `-d<n>` = last n forwards dense, by a wrap
  of `_is_sol_dense_step`; each record carries `dense_tail`, `sol_dense_set`, `sol_dense_ok`), job1762t.sh,
  cases1762t.json (st1-3 + ex4); chain tail1762.sh.
- Chain `tail1762` started detached at 09:24:29 PST (pid 2897507). Log
  `/home/smarton/fasth3/data/flash-still/tail1762/chain.log`; rc file `tt-project/state/runs/7002/tail1762.rc`;
  check `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7002/tail1762.rc`. It stages the kit on
  yyz2-c21u08, takes the box lock (waits behind task 1758's hold), sends up to 4 jobs of 560 s, fetches into
  `/home/smarton/fasth3/data/flash-still/out/t1762dt-served/`. Last line `TAIL1762 DONE rc=<code>`.
- Plan of 15 clips (label t1762dt-served): text st1: warm-up `wst1s-...-s42` (2-6), `-s42-d1`, `-s43-d1`, `-s42-d2`,
  `-s43-d2`, `-s42-d5` (all dense), `-s42-d3`, `-s42-d4`; first+last ex4: warm-up, `-s42-d1`, `-s42-d2`, `-s42` (2-6),
  `-s42-d5`, `-s42-d3`, `-s42-d4`.

Next step (exact):
1. Write and run the read script `tt-project/t1762/post1762t.sh` (through fasth3-cpu): crf 23 re-encodes of the new
   clips (x264 line of scripts/enc23.sh) into `/home/smarton/fasth3/data/flash-still/enc23/`; text flicker with
   `t1700/flicker1634c.py` against stock `t1762fl-served-st1s-n243-f6-t-s42/43` (export and crf 23); first+last
   windows with `/home/smarton/chat-run/first.py <ex4-first.png> <crf 23 clips>` (static text / leaves) beside task
   1736's stock (0.07 / 0.05), 2-6 (0.16 / 0.22) and Console (0.15 / 0.14); seconds and split from each record's
   `call_s`, `step_t`; bgstab pairs; pairs to `/home/smarton/fasth3/private/flash-still/pairs/`.
2. Checks: every record `sol_dense_ok` true; first+last `noise_sha256` video 86f4a49f..., audio 0373310f... (task
   1736's); warm-up `wst1s` frames against `t1762fa-served-st1s-n243-f6-t-s42.json`; `-d5` against stock.
3. Notes `FIRST: flash dense-tail`, then `ROWS flash dense-tail: ...` ending in the candidate line; o749 receipt.
4. Text VBench (job vb1762text of run 6992, rc file not there at 09:26 PST): tpic.py, fill VB-TEXT / VBTEXT, final.py.
5. Hand-off by 10:40 PST; if the chain still runs: `waiting`, standard, on the tail1762 rc check.

## State at 09:33 PST (run 7002, after the 4th compaction)

- Read scripts committed (6220c0357dc1): `post1762t.sh` (crf 23, flicker, first+last windows, background, pairs, views;
  run as `tt-project/harness/bin/fasth3-cpu bash tt-project/t1762/post1762t.sh`) and `rows1762t.py`
  (`python_env/bin/python -I tt-project/t1762/rows1762t.py`: rows, checks, verdict by RULE.txt block 4).
- Chain `tail1762` (pid 2897507, since 09:24:29 PST) still waits at its staging step in the yyz2-c21u08 lock queue
  (behind task 1764's exclusive request and task 1758's hold). No device job of mine has run yet.
- Idea in work: Console clip of the cafe prompt (st1, seeds 42 and 43) through a wrapper that imports
  `tt-project/t1745/console1745.py` (key read inside that script, never printed), then crf 23 and flicker1634c.py,
  for the "beside Console" figure on text. Only if under 15 minutes.
- Next: when `/home/smarton/fasth3/data/flash-still/out/t1762dt-served/` has the clips: post1762t.sh, rows1762t.py,
  notes `FIRST: flash dense-tail` and `ROWS flash dense-tail: ...`, TABLE.md rows, `ttp obligation receipt o749`.
- Hand-off by 10:40 PST. If the chain still runs then: `waiting`, retry_when
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7002/tail1762.rc`.

## State at 09:42 PST (run 7002, after the 5th compaction)
- Chain `tail1762` (pid 2897507, started 09:24:29 PST) still waits at its staging step in the yyz2-c21u08 lock queue
  (task 1772 held the box from 09:35 PST, task 1764 next). No dense-tail clip exists yet.
  Other boxes at 09:36 PST: yyz2-d35u02 held by Quad task 15777, yyz2-d30u08 by Quad task 15829; f201, f202 and
  om-f3-gbh02: `fasth3-warm-cover` exits 75. So yyz2-c21u08 stays the route.
- Console clips of the cafe prompt (text alone, LightX2V, seeds 42 and 43) are made (`console1762.py`):
  `/home/smarton/fasth3/data/flash-still/console-text/clips/ttc-lx-st1s-t-s4[23]/` (20.4 s and 19.3 s submit to file).
  Read (`consoleread1762.sh`, crf 23, each clip's own still area of 2.5% of the frame): seed 42 0.0367, seed 43 0.0282
  (exported seed 42 0.0590). Beside it: stock Flash 0.0192 / 0.0111, the 2-6 arm 0.1779 / 0.1654. Note sent 09:41 PST.
- RULE.txt block 5 (written before the Console read): on text the Console branch is the arm under Console's clip of the
  same seed, on both seeds; a tail that holds only that way is reported as "under Console's, over stock's".
- `rows1762t.py` prints the Console rows and both branches. `after1762t.sh` runs detached (`after1762t`): it waits for
  `runs/7002/tail1762.rc`, then runs post1762t.sh and writes `/home/smarton/fasth3/private/flash-still/rows/dt/rows.txt`.
  Its rc file: `tt-project/state/runs/7002/after1762t.rc`.
- Next step: hand off `waiting` on that rc file (waiting.json). On the wake: read rows/dt/rows.txt, look at the pairs
  `pairs/tail-*`, notes `FIRST: flash dense-tail` and `ROWS flash dense-tail: ...`, TABLE.md rows,
  `ttp obligation receipt o749`, the text VBench rows if `runs/6992/vb1762text.rc` exists, then the `done` hand-off.

## State at 10:38 PST (run 7023)
- Dense-tail job t1762dt1-174513 (09:45-09:55 PST, rc 0, 15 clips) is read: `/home/smarton/fasth3/private/flash-still/rows/dt/rows.txt`.
  Notes `FIRST: flash dense-tail` and `ROWS flash dense-tail:` are sent (candidate T2 = forward 1 dense, 2-4 sparse,
  5-6 dense, by the Console branch only: text 1.80x and 2.21x stock, under Console's; T1 misses; only "forward 2
  sparse" holds at stock's level, saving 0.7-0.8 s). TABLE.md has section 5 with these rows.
- Text VBench of the 2-6 arm is read (`rows/text-picture.txt` section 3): motion smoothness lower on 6 of 6, background
  consistency on 5 of 6, beyond spread B. Note `ROWS flash still text VBench` is sent; verdict.md carries the line.
- S5 (full lines of T2): chain `tailf1762` (`tailf1762.sh`) ran job t1762df1-183041 on yyz2-c21u08, 10:30:41-10:34:40 PST,
  rc 0, 239 s, 12 clips, all fetched to `/home/smarton/fasth3/data/flash-still/out/t1762df-served/` (the RATE note said
  10:38 PST for the start: the real start was 10:30:41 PST).
- Console clips of the library and doorstep prompts (`console1762f.py`; the library seed 42 came back with no file, so
  one more request through `console1762g.py` gave `ttc-lx-st2s-t-s42r2`).
- Running detached from run 7023: `post1762f` (`post1762f.sh`: crf 23, flicker, first.py, bgstab, pairs, sheets into
  `rows/df/`, log `rows/df/post.log`, ends with "POST1762F DONE") and `vb1762t2` (fasth3-score --list
  `/home/smarton/fasth3/data/flash-still/vb/t2.list`: 9 T2 clips and the 3 all-dense first+last clips, logs in `vb/logs/`).
- Next: `python_env/bin/python -I tt-project/t1762/rows1762f.py > rows/df/rows.txt`; look at the sheets
  `sheets/tail-T2-*`; note `ROWS flash dense-tail full lines: ...`; `rows/df/section.md` and `python3 -I scripts/final.py`
  (in `/home/smarton/fasth3/private/flash-still`); message.txt, summary.txt; hand-off. VBench rows still out at the
  hand-off: `waiting` on `runs/7023/vb1762t2.rc`, then rerun rows1762f.py.

## State at 10:41 PST (run 7023, after the 3rd compaction)
- Full-lines job of T2 (DsssDD): t1762df1-183041 on yyz2-c21u08, 10:30:41-10:34:40 PST, rc 0, 12 clips fetched.
- `post1762f` (detached, `runs/7023/post1762f.rc`): READ-DONE at 10:37:55 PST (flicker and first.py reads done);
  background, pairs, views and sheets still running. Log: `/home/smarton/fasth3/private/flash-still/rows/df/post.log`.
- `vb1762t2` (detached, `runs/7023/vb1762t2.rc`): 12 clips on yyz2-c31u02, motion_smoothness in the list, over an hour.
- First T2 text flicker rows at crf 23 (stock | 2-6 | T2 | x stock): cafe s42 0.0192 | 0.1779 | 0.0346 | 1.80;
  cafe s43 0.0111 | 0.1654 | 0.0246 | 2.21; library s42 0.0222 | 0.1266 | 0.0220 | 0.99; library s43 0.0129 | 0.1020 |
  0.0185 | 1.43; doorstep s42 0.0103 | 0.2014 | 0.0198 | 1.92; doorstep s43 0.0087 | 0.1905 | 0.0176 | 2.03.
  T2 is over 1.10 x stock on 5 of 6 and under Console's where Console is read.
- Update of 10:38 PST (order o818, message 5376, audio decode traces across a change of clip length): a new task of the
  coordinator's, nothing of it is this task's work; its text was cut at 500 characters in the update.
- Next: when post.log ends with `POST1762F DONE`: `python_env/bin/python -I tt-project/t1762/rows1762f.py >
  /home/smarton/fasth3/private/flash-still/rows/df/rows.txt`; look at sheets `sheets/tail-T2-*`; note
  `ROWS flash dense-tail full lines: ...`; write `rows/df/section.md`, run `python3 -I scripts/final.py` in
  `/home/smarton/fasth3/private/flash-still`; message.txt, summary.txt, metrics.json, followups.json; hand-off
  (`waiting` on `runs/7023/vb1762t2.rc`, wake standard, while the VBench rows are out; then rerun rows1762f.py).

## State at 10:45 PST (run 7023, after the 4th compaction)
- Done: `rows/df/rows.txt` built (sections 1-4, 6, 7; section 5 VBench reads "(not yet)" on 9 rows); 9 of 9 sheets
  `sheets/tail-T2-*` looked at (no smear, pasted panel, blur or lost identity; text T2 paints another scene, not a
  miss); note `ROWS flash dense-tail full lines: ...` sent at 10:41 PST (text in `note-df.txt`; the progress line on
  o749 says 10:47 PST by a slip, 10:41 PST is right); `rows/df/section.md` written and TABLE.md rebuilt
  (`python3 -I scripts/final.py`: 494 lines, 0 PENDING).
- T2 (DsssDD) full lines, the read: seconds hold (1.73-2.70 s saved on 9 of 9; text 11.42-11.75 s, first+last
  12.80-13.10 s); first+last holds flicker, background (1.02, 0.85, 0.64) and brightness on 3 of 3; text flicker at
  crf 23 is under Console's on 6 of 6 but over 1.10 x stock on 5 of 6 (0.99, 1.43, 1.80, 1.92, 2.03, 2.21) and the
  background bar misses on 3 of 6 (library s42 1.33, doorstep s42 and s43 1.30). By RULE.txt T2 does not hold
  stock's picture on text. No preset, nothing to the serving project.
- Out: VBench of T2 (`vb1762t2`, `runs/7023/vb1762t2.rc`; at 10:43 PST running, 12 logs, 0 with a `VB ` line).
- Hand-off files rewritten for the whole answer: message.txt, summary.txt, metrics.json, followups.json,
  waiting.json; placeholder `VBT2` stands where T2's VBench row goes (result1762.py refuses `done` while it is there).
- Next, when `ttp detach --check tt-project/state/runs/7023/vb1762t2.rc` passes: `python_env/bin/python -I
  tt-project/t1762/rows1762f.py > /home/smarton/fasth3/private/flash-still/rows/df/rows.txt`; read its section 5;
  rebuild `rows/df/section.md` (rows.txt sections as "### " headings and "- " bullets under the heading, job line and
  note-df.txt lines) and run `python3 -I scripts/final.py` in `/home/smarton/fasth3/private/flash-still`; send the
  note `ROWS flash dense-tail VBench: ...`; replace `VBT2` in message.txt and summary.txt; `ttp obligation receipt
  o749 "<evidence>"`; `tp-commit`; `python3 -I tt-project/t1762/result1762.py <run dir> done`.
- 10:44 PST: correction note sent (first+last flicker of T2 holds stock's 1.10 bar on 2 of 3 seeds, not 3 of 3: seed 42
  leaves 0.06 against 0.04); section.md and TABLE.md carry the corrected read; note-df.txt has it appended.
- 10:47 PST: hand-off `waiting` written (run 7023) on `runs/7023/vb1762t2.rc`; hand-off files committed (196f4262a822).
  At the wake: the "Next" steps above; `result1762.py <run dir> done` refuses while `VBT2` is in message.txt or summary.txt.

## Run 7030 (10:52 PST 12-13): Update of message 5386 (arm T3, rule block 6)

State at 11:18 PST.
- RULE.txt block 6 committed (5f34c972ee1e) before any T3 clip was read. Never rewritten.
- T3 job `t1762dg1-185436` on yyz2-c21u08, 10:54:36-11:02:32 PST, rc 0, 476 s on the device, 29 of 29 clips
  (stock -d5, T2 -d2, T3 -d3 on nine clips, same noise). Chain: `tailg1762.sh`. Out: `out/t1762dg-served/results.jsonl`.
- CPU reads done (`post1762g.sh`, rerun as post1762g2 after a missing `T=` line): rows in
  `/home/smarton/fasth3/private/flash-still/rows/dg/` (`rows.txt` by `rows1762g.py`, `bg.jsonl`, `flicker-*.json`,
  `first-*.txt`, `fine.json` by `fine1762g.sh`), pairs `pairs/tail-T3-*` (18), sheets `sheets/tail-T3-*.jpg` (9).
- Seconds stock | T2 | T3: text 13.76-13.95 | 11.43-11.78 | 12.31-12.57; first+last 14.77-14.87 | 12.77-12.84 | 13.45-13.79.
  T2 saves 2.15-2.40 s text, 2.00-2.05 s first+last; T3 saves 1.36-1.59 s text, 1.08-1.34 s first+last.
- Text flicker crf 23: T2 and T3 under Console's on 6 of 6. T3 against 1.2 x stock: 4 of 6 hold; cafe s43 1.23 and
  doorstep s43 1.23 are over (each 0.0003 grey levels over the bar). First+last (fine.json, four decimals): T3 holds
  s43 and s44, s42 leaves window 1.25 x stock is over. So T3's stricter line holds on 6 of 9: MISSES.
- Background (bar 1.10): T3 8 of 9 (library s42 1.398 misses); T2 6 of 9 (library s42, doorstep s42, doorstep s43 miss).
- T2 VBench on CPU (vb1762t2 rc 0): 5 of 8 lines inside stock's seed range; outside: text background (-0.0016),
  text motion (-0.0003), first+last imaging (-0.0008). Note `ROWS flash T2 VBench: outside` sent 11:16 PST.
- Item (4): HyperFlow 8 as served, first+last ex4 seeds 42-44 on record (t1712); T2 at or under its figure in both
  windows on all three seeds. Text prompts with HyperFlow 8: not on record.
- By block 6 as written the arm to serving is "neither" (T2 misses VBench, T3 misses 1.2 x stock on 3 of 9).

Outstanding: device-backend VBench `vb1762t3` (27 clips, list `/home/smarton/fasth3/data/flash-still/vb/t3dev.list`,
logs `vb/logs-dev/t1762g-<tok>.log`, rc `tt-project/state/runs/7030/vb1762t3.rc`; exit 75 = box busy: run again).

Exact next step: when the rc file is there, `python_env/bin/python -I tt-project/t1762/rows1762g.py >
/home/smarton/fasth3/private/flash-still/rows/dg/rows.txt`, read section 5 (device rows, T3 against stock's seed
range), CPU-rescore lines within 0.002 of the bar (`vb/t3cpu.list`, tags `t1762-t1762dg-served-<tok>-d3`), send
`ROWS flash T3:` and `ROWS flash arm to serving:` (neither), update message.txt/summary.txt (placeholder VBT2),
metrics.json, followups.json, then `result1762.py <run dir> done`.

### Run 7030, state at 11:24 PST (after the 4th compaction)
- Done: message.txt rewritten (placeholder VBT3LINE on T3's VBench line), summary.txt rewritten (same placeholder), followups.json (2 entries), result1762.py refuses `done` while a placeholder is left.
- Verdict by RULE.txt block 6: neither (T2 VBench outside on 3 of 8 CPU lines; T3 over 1.2 x stock on 3 of 9 clips). It does not depend on T3's VBench rows.
- Out: device scoring job vb1762t3 (rc file tt-project/state/runs/7030/vb1762t3.rc; 18 of 27 logs at 11:22 PST).
- Next: when the rc file is there, rerun rows1762g.py > private/flash-still/rows/dg/rows.txt, fill VBT3LINE in message.txt and summary.txt, send `ROWS flash T3:` then `ROWS flash arm to serving:` (first word neither; no note to sulphur), metrics.json T3 keys, rows/dg/section.md into TABLE.md, receipts o749 and o825, tp-commit, result1762.py <run dir> done.

### Run 7030, state at 11:27 PST
- Sent: `ROWS flash T3:` and `ROWS flash arm to serving:` (neither) at 11:26 PST; update acked for message 5401 (raw-clip head line: in rows1762g.py section 3, rows/dg/section.md, message.txt, the T3 note). Progress filed on o749 and o825 (receipts at the done hand-off).
- T3 first+last device VBench: imaging inside (+0.0002); subject -0.0008, background -0.0009, motion -0.0001 below stock's lowest; all within 0.002 of the bar -> CPU scoring of the nine T3 clips started 11:24:47 PST: detached `vb1762t3cpu` (list /home/smarton/fasth3/data/flash-still/vb/t3cpu.list, rc tt-project/state/runs/7030/vb1762t3cpu.rc, logs vb/logs/t1762-t1762dg-served-<tok>-d3.log).
- Device job vb1762t3: 18 of 27 logs (all first+last, 3 of 6 text); the last batch waits on the yyz2-c21u08 lock. The CPU rows supersede it; if it still runs when the CPU rows are in, stop it by its own pid (in its .pid / detach record) rather than wait.
- New: tt-project/t1762/section1762g.sh rebuilds rows/dg/rows.txt, rows/dg/section.md and TABLE.md (final.py now appends the T3 section). metrics.json has the T3 keys.
- Exact next step when vb1762t3cpu.rc exists: `tt-project/t1762/section1762g.sh`; `grep -n -E "^(CPU|device) \| T3|^CPU T3|CPU-RESCORE" /home/smarton/fasth3/private/flash-still/rows/dg/rows.txt | cut -c1-330`; replace VBT3LINE in message.txt and summary.txt; send `ROWS flash T3 VBench:` note; `ttp obligation receipt o749 ...` and `o825 ...`; tp-commit; `tp-commit --check`; `python3 tt-project/t1762/result1762.py $TTP_RUN_DIR done`.

## Run 7038, state at 11:47 PST (update of 11:38 PST: message id 5404, T2 goes ahead by the agent's word)
- Ack sent ("update: message id 5404 taken"). RULE.txt: one dated line appended under block 6 (the agent's decision beside
  the verdict "neither"); nothing above it changed.
- This task writes no key code, sends nothing to the serving project, runs no further arm and no new device job.
  A separate code task (queued 11:38 PST) writes the keys for T2 and T3 and proves its clips against mine.
- Kept in place for it (do NOT run clean1762.sh): on yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/t1762/ (out/t1762dg-served
  clips, records, frames/, noise/; job1762t.sh, drive1762t.py, cases1762t.json, tasks/served-sol5d1-...env,
  tree-3dba04a274bc); here /home/smarton/fasth3/data/flash-still/out/t1762dg-served/ and tt-project/t1762/.
  Box listing read 11:44 PST (boxls1762.sh, log runs/7038/boxls1762.log): 29 mp4, noise files there, kit and pictures
  have the same sha256 as here. Hash list written: /home/smarton/fasth3/private/flash-still/rows/dg/HASHES.tsv.
- Note `PATHS flash arms:` sent 11:46 PST.
- message.txt and summary.txt carry the decision, the code task and T2's three background misses (library s42 1.33 x
  stock's 0.0123; doorstep s42 and s43 1.30 x, 0.0043 against 0.0033; records rows/df/bg.jsonl). VBT3LINE still open.
- Left: when runs/7030/vb1762t3cpu.rc exists: `tt-project/t1762/section1762g.sh`; read the `CPU | T3` and `CPU T3:` lines
  of rows/dg/rows.txt; replace VBT3LINE in message.txt and summary.txt; note `ROWS flash T3 VBench:` with the raw-clip
  head line and T2's three background-miss clips; stop device scoring job vb1762t3 by its own pid if it still runs;
  `ttp obligation receipt o749` and `o825`; tp-commit; `tp-commit --check`;
  `python3 tt-project/t1762/result1762.py $TTP_RUN_DIR done`.

## Run 7038, hand-off at 11:55 PST: waiting, the last step is in the wait
- Times of the section above corrected (it was written at 11:47 PST; box listing 11:44 PST, PATHS note 11:46 PST).
- Device first read of T3 complete (vb1762t3 rc 0, rows rebuilt 11:48 PST): 8 lines, inside on 3; text background
  outside by 0.0162 on one clip (doorstep seed 43, 0.9685 against stock's lowest 0.9847), the other four misses within
  0.002 of their bar. The CPU rows decide the reported line.
- CPU job vb1762t3cpu: the nine fast parts done by 11:52 PST, the nine motion-smoothness parts still running; no rc file
  at 11:52 PST. Not polled.
- The rest is the wait step `tt-project/t1762/final1762.py --send` (on_pass_cmd of the waiting hand-off; probe:
  `ttp detach --check tt-project/state/runs/7030/vb1762t3cpu.rc`): rows rebuilt, T3's CPU line in place of VBT3LINE in
  message.txt and summary.txt, metric t3_vbench_cpu_lines_inside, commit, note `ROWS flash T3 VBench:` with T2's three
  background misses, receipts of o749 and o825, done hand-off to TTP_RESULT. Its outputs and markers:
  /home/smarton/fasth3/private/flash-still/final/. It exits non-zero before any note when a row is out or a line has
  another shape; then a model run finishes by hand (the same steps, then `result1762.py <run dir> done`).
- Tested at 11:53 PST on T2's CPU lines relabelled T3 (the line builder) and on today's rows (refused: not yet).
- Still in force: no further arm, no new device job, nothing to the serving project, no key code; clean1762.sh not run.

## Last step (final1762.py), 11:55 PST 12-13

- The CPU scoring of T3's nine clips ended (rc 0); rows rebuilt.
- T3 VBench: on CPU (the nine T3 clips) inside on 3 of 8: text subject and imaging; first+last imaging. Outside on 5, lowest T3 clip against stock's lowest: text background consistency 0.9681 against 0.9849 (4 of 6 clips inside, 5 with the scorer's spread of 0.0008); text motion smoothness 0.9955 against 0.9971 (5 of 6 clips inside); first+last subject consistency 0.9727 against 0.9734 (1 of 3 clips inside, 2 with the scorer's spread of 0.0005); first+last background consistency 0.9817 against 0.9828 (2 of 3 clips inside); first+last motion smoothness 0.9946 against 0.9947 (2 of 3 clips inside, 3 with the scorer's spread of 0.0003). T3's misses are then the flicker line on 3 of 9 clips, the background on 1 of 9 and these VBench lines.
- Line written into message.txt and summary.txt; note `ROWS flash T3 VBench:` with T2's three background misses; receipts of o749 and o825; done hand-off. Nothing is left for this task.
- The clips, hash lists, inputs and driver stay in place for the key task's proof (clean1762.sh not run).
