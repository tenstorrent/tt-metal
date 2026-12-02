# task #1122 notes (worker run 4098; times PST unless marked)

Read first. Order in force: the 23:17 PST 12-01 update (user msg 2334): only HyperFlow 8 forwards and LightX2V 4 forwards on base H3;
no 10Eros-Max, Turbo or Mystic clip is rendered, read or measured. Versions from one start noise: (e) tt-metal main ef845e9eb28a as it is,
(d) ltx-rt with every optimization of ours switched back, (a) ltx-rt as served; b and c only where a and d differ visibly.

## Where things are
- Result folder (the chat agent cuts its own crops from it): /home/smarton/fasth3/private/served-vs-dense/
  clips/ (mp4 + index.jsonl, one record a clip), pairs/, crops/ (8-frame sheets, crops/look/ = frame, next frame, diff x8, spread x8),
  strips/, measures/first.txt (the chat agent's first.py), RULE.txt (written before any clip; never rewritten), TABLE.txt, README.
- Raw job output: /home/smarton/fasth3/data/t1122/out/<label>/ (<clip>.json records; yuv removed after export).
- Tree of arms a-d: /home/smarton/fasth3/data/t1122/tree-9cf21b09f31b (python of the served commit 9cf21b09f31b, policy.py identical
  to served) on the t889 build (637749d9365e). Arm e: tt-project/worktrees/t1108-main at ef845e9eb28a.
- Scripts here: run1122.sh / run1122e.sh (job scripts), drive_t1122.py (arms: a none; b H3_SOL_ATTN=0; c b + MINIMAX_H3_LOWRES_STEPS=0;
  d c + load-time switches of label <model>.d; e main), chain1122.sh (one chain a label), seq1122.sh (starts the chains in order, at most
  3 of ours in the broker), early1122.sh/.py (notify the clip paths the minute they are exported), post1122.py (export, strips, crops,
  pairs), measure1122.sh (first.py on all clips, then table1122.py -> TABLE.txt).

## Jobs (blx04 broker, 600 s, preemptable)
| chain | label | job | what | state |
| j1 | hf | 092 | HyperFlow a/b/c, ex4 s42, ex1 s42, ex4 s43, 10 s text | done 23:10, exported, read |
| -  | turbo | 095 | 10Eros-Max Turbo | withdrawn by me 22:59 (never ran); out by user msg 2334 |
| j2 | hf.d | 096 | HyperFlow arm d, ex4/ex1 s42 10 s (+ optional s43, 6 s) | see below |
| j4 | lx | 103 | LightX2V a/b/c ex4/ex1 s42 10 s (+ optional) | queued 23:06 |
| j5 | lx.e | 105 | LightX2V on main, ex4/ex1 s42 10 s | queued 23:15 |
| j6 | hf.e | (seq1) | HyperFlow on main, ex4/ex1 s42 10 s | submit retried every 300 s until fewer than 3 of ours are in the broker |
| j7 | lx.d | (seq1) | LightX2V arm d | not yet submitted |
| j8 | hf | (seq1) | HyperFlow as served on the ex4 start frame seed 44 (token ex4s), 6 s text | not yet submitted |
| j9 | hf.d | (seq1) | HyperFlow arm d on the ex4 start frame seed 44 | not yet submitted |
The sequencer runs detached: `ttp detach seq1` (log and rc: tt-project/state/runs/4098/seq1.log, seq1.rc). Each chain writes
jN.state (job ids), jN.log, jN.exported (after its post), jN.done (rc at exit) here. A chain retries a refused submit 40 times, 300 s apart.

## Result so far (job 092, HyperFlow 10 s text 1344x768; an AI read stills, crops and difference panels; nobody watched motion)
- As served the 8 forwards ran LLdddsss: 2 low-res (latent 32x56), 3 dense, 3 Sol-Attn sparse (tau 1.0, dense steps 3, no sinks).
  b (H3_SOL_ATTN=0) LLdddddd, c (b + MINIMAX_H3_LOWRES_STEPS=0) dddddddd. Same start noise in all (video 3fde9827836fc7a0 seed 42,
  79fed4900cfd250f seed 43).
- On still texture arm a changes visibly more from frame to frame than arm b (the same picture), in 3 of 3 sets; b and c are as dark as
  each other in the difference panels. By RULE.txt: the served default shimmers where all dense does not.
- Sent: high notify with the finding and the setting (H3_SOL_ATTN=0 at the worker, or H3_SOL_DENSE_JOB=1 a request;
  MINIMAX_H3_LOWRES_STEPS=0 for arm c) at 23:28; note to sulphur d14a5f888c440445 (finding1.notify.txt, sulphur.note.txt here).
- Warm device seconds a clip, as the job log has them: a 14.8-14.9, b 17.1-17.5, c 20.2-20.9; d 30.8 (3.45 s a forward).

## Next steps
1. When a chain has exported (jN.exported): read crops/look/<set>-still-1.png and -still-2.png (arm rows a, b, c, d, e), then
   `bash measure1122.sh` (first.py + TABLE.txt), then `ttp notify` one line a pair, with attention mode, defaults still on, device seconds.
2. Step 3 of the update: if d shimmers and e does not, name the remaining ltx-rt differences by commit; if e shimmers too, say at once
   that the fault is in code main shares. Arm e counts only if its noise sha256 equals the served tree's (RULE.txt).
3. Still-camera cell (j8, j9): run /home/smarton/chat-run/tcrop.py (read only, -I, from data/t1122/tmp) on windows 1150,300,192 and
   0,270,192 with the hf ex4s clips beside /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/clips/main-hf-ex4-s44.mp4.
4. Not built: the 448x256 4 s device twins of order o410 (my drivers have one size; the reference task's start noise is needed).
5. Hand-off: result.json `message` holds the full answer for the chat; `no_push`.

## State at 23:42 PST 12-01 (run 4098)
- Job 096 (j2, hf.d) ended exit 0: 6 clips, all dddddddd, exported; read: d looks like c (dark difference panels on still texture). Arm d notify queued (armd.notify.txt).
- j6 (hf.e, main): two submits refused by the lint's 3-jobs-a-task limit, third try submitted job 106 at 23:35 PST.
- Queue at 23:37 PST: 098 running (sulphur), 099, 100, then ours 103 (lx a/b/c), 105 (lx.e), 106 (hf.e), then task 1131's 107, 108.
- seq1 (detached, pid 2655374, log state/runs/4098/seq1.log) starts j7 (lx.d), j8 (hf ex4s s44 + 6 s), j9 (hf.d ex4s) as places free up; each chain exports and posts by itself.
- measures: `bash measure1122.sh` (first.py on all clips, then TABLE.txt). README = README.head + README.reading (rewrite README.reading, then cat).
## Next wake
1. Read crops/look sheets of the new sets (lx a/b/c, lx.e, hf.e); check e's noise sha256 equals a's (RULE.txt); rerun measure1122.sh.
2. Step 3 logic: d dark and e dark -> shimmer is Sol-Attn only; e shimmers -> say at once the fault is in code main shares.
3. Start-frame cell: tcrop.py windows 1150,300,192 and 0,270,192 beside main-hf-ex4-s44.mp4 and ltxrt-box-hf-ex4-s44.mp4 (fine-noise/main-vs-ltx-rt/clips).
4. Notify each reading; update README.reading; tp-commit; obligation progress o408, o379, o413; final result.json with `message`.
