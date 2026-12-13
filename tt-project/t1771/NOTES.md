# Task 1771 notes (stream 3 small + 2 full against as served and 4 + 2)

State at 09:00 PST 12-13 (run 6995):
- Rule written before any clip: RULE-1771.txt (commit c5cb1cd313f3).
- Scripts here are task 1741's, renamed, with the 3 + 2 arm added to drive1771.py (regex, RECIPES, REFINE_OF) and
  fin1771.sh / measure1771.sh / secs1771.py cut to one label em-b1771 (as served | 3 + 2); em-c1771 (4 + 2 | 3 + 2) is a
  second line of plans1771.txt for the pairs.
- Not yet edited: eq1771.sh (arm list), table1771.py (header: the card's 8 small + 3 full recipe, Console row), a
  frame-sheet script.
- Next: stage on yyz2-d30u08 (stage1771.sh yyz2-d30u08 <base tree>), ledger entry, then
  `ttp detach chain1771 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1771/chain1771.sh yyz2-d30u08 em-b1771 <12-clip plan>`
  with the plan: as served s44-w,s44,s42,s43; f3r2-2p s44-w,s44,s42,s43; f4r2-2p s44-w,s44,s42,s43.
- After the job: compare frames_sha256 of the rows with /home/smarton/fasth3/data/t1741/out/em-b1741/results.jsonl;
  4 + 2 equal -> its figures are task 1741's table, its frames/encodes are taken from task 1741 here. Then
  `ttp detach fin1771 -- tt-project/t1771/fin1771.sh` (reuse, pack, fetch, unpack, measure, score).
- Data: /home/smarton/fasth3/data/stream-3p2/ ; pairs: /home/smarton/fasth3/private/eros-mystic-levers/ (1771 in names).
- Obligation o779: progress recorded for the rule commit; receipt once rows and pairs exist.

## State at 09:00 PST 12-13 (run 6995, after compaction 4)
- Scripts done and syntax-checked: eq1771.sh (three arms + Console row), table1771.py (model-card header line),
  sheet1771.py (frames 8, 24, 120, 235; fur and sign crops at double size; a row per clip).
- Staged on yyz2-d30u08 at 08:55 PST (base t1725/tree-3dba04a274bc); ledger entry 9961 (close after the box is cleaned).
- Chain started detached 08:56 PST: log tt-project/state/runs/6995/chain1771.log, rc file chain1771.rc beside it.
  First try busy (75): a Quad check's telemetry collector held the chips; the chain retries 3 x 120 s by itself.
  If it ends `CHAIN_END rc=75`: start the same command again under a new detach name once the chips are free.
- After CHAIN_END rc=0: hash check against task 1741's results.jsonl; `python3 tt-project/t1771/secs1771.py >
  /home/smarton/fasth3/data/stream-3p2/SECONDS.md`; RATE note; `ttp detach fin1771 --idle-ok "waits on the yyz2-d30u08
  lock and the route" -- tt-project/t1771/fin1771.sh` (FIN_EXTRA="em-ex4fl-10-f4r2-2p" only if 4 + 2 differs from task
  1741's by frame hash); eq1771.sh detached (waits for fin/measure.done); sheets with sheet1771.py; pairs 4 + 2 | 3 + 2
  by a direct tt-project/t1712/pairs1712.sh call; ROWS note; reply 41be99d1121d657c; SENT note; o779 receipt.

## State at 09:06 PST 12-13 (run 6995): the device job is done, the reads run detached
- Device job t1771-em-b1771-1-165810 on yyz2-d30u08: 12 clips in 193 s, rc 0, CHAIN_END rc=0, twin BYTES_EQUAL.
  As-served and 4 + 2 clips equal task 1741's by latent_sha256 and frames_sha256 on every seed (and task 1712's as
  served): the 4 + 2 figures are task 1741's tables verbatim; only the three 3 + 2 packs are fetched.
- Seconds (/home/smarton/fasth3/data/stream-3p2/SECONDS.md), seeds 42/43/44: 3 + 2 8.38/8.38/8.36 (mean 8.37);
  as served 9.26/9.27/9.25 (9.26); 4 + 2 9.05/9.09/9.07 (9.07). Gap to 8.0 s: 3 + 2 +0.37 s. Residue 0.000 on every row.
  Seed 44 of 3 + 2: 3 x 0.664 + 2 x 1.873 + upscale 0.30 + between 0.25 + encodes 0.47 + decodes 1.55 + rest 0.07 = 8.36.
- Notes sent: FIRST (seconds of seed 44), RATE 10:15 PST. Progress result reported for the job.
- Detached in run 6995 (rc files under tt-project/state/runs/6995/):
  1. fin1771 (reuse, pack, fetch, unpack, measure, score): log /home/smarton/fasth3/data/stream-3p2/fin/fin.log,
     last line FIN_END rc=<n>. rc 75 = lock or route busy: start it again (it resumes by its <step>.done files).
  2. eq1771 (waits for fin/measure.done): /home/smarton/fasth3/data/stream-3p2/eq/EQ.md, eq.log ends EQ_END rc=<n>.
  3. post1771 (POST_WAIT=1, waits for EQ_END): pairs pair-42v32-1771-s<seed>.mp4 and sheets sheet-1771-s<seed>.png
     under /home/smarton/fasth3/private/eros-mystic-levers; log .../stream-3p2/post/post.log, POST_END rc=<n>.
- Next (needs judgement): read measures/em-b1771/TABLE.md + eq/EQ.md; verdict by RULE-1771.txt per figure and seed
  (text flicker, leaves flicker, pulse, largest luma offset, sharpness f8 and f24, last-frame offset, PSNR to the last
  picture, background stability) against the as-served spread; VBench from the score step when there (does not hold
  the rows back). Then: ROWS note (three arms per seed, Console row, seconds, gap, verdict, pairs' paths); reply to the
  serving project `ttp note --reply 41be99d1121d657c` (<1000 chars, PST time, `[Authored by AI]`): keys if it holds
  (4 + 2's keys with MINIMAX_H3_LOWRES_STEPS=3), else rows marked not recommended with the figure that missed; SENT
  note; `ttp obligation receipt o779`; clean the box under `ttp lock --cpu` (own files only), `ttp machines change
  close 9961`; tp-commit; result.json with message, cells stream32-s42/-s43/-s44/-seconds, no_push.

## State at 09:08 PST 12-13 (hand-off `waiting`, run 6995)

- Device job done (t1771-em-b1771-1-165810, rc 0). Seconds in `/home/smarton/fasth3/data/stream-3p2/SECONDS.md`:
  3+2 8.38/8.38/8.36 (s42/43/44), as served 9.26/9.27/9.25, 4+2 9.05/9.09/9.07; residue 0.000.
- As-served and 4+2 clips equal task 1741's by latent and frames sha256: their picture figures are task 1741's
  tables verbatim (`/home/smarton/fasth3/data/t1741/measures/em-b1741/TABLE.md`, `/home/smarton/fasth3/data/t1741/eq/EQ.md`).
- Detached in run 6995: `fin1771` (at step reuse, waits for the yyz2-d30u08 cpu-only lock that task 1770's
  chain has held since 09:03 PST), `eq1771` (waits for fin/measure.done), `post1771` (POST_WAIT=1, waits for EQ_END).
- If `fin/fin.log` ends `FIN_END rc=75` (lock or route busy): start fin again detached under a new name
  (`ttp detach fin1771b --idle-ok "waits on the yyz2-d30u08 lock and route" -- tt-project/t1771/fin1771.sh`),
  then eq1771.sh and `POST_WAIT=1 tt-project/t1771/post1771.sh` again the same way; fin resumes by `<step>.done`.
- As-served spreads for the rule (seeds 44/42/43): text 0.01; leaves 0.01; largest luma offset 0.12; sharpness
  f8 0.02, f24 0.02; last-frame offset 0.16; PSNR 0.1 dB; pulse eq-enc 0.014.
- Next (needs judgement): read `measures/em-b1771/TABLE.md` + `eq/EQ.md`; verdict by RULE-1771.txt; ROWS note;
  reply `ttp note --reply 41be99d1121d657c`; SENT note; `ttp obligation receipt o779`; clean the box and
  `ttp machines change close 9961`; tp-commit; result.json (message, cells stream32-s42/-s43/-s44/-seconds, no_push).
- 09:09 PST: `tail1771` detached (tt-project/t1771/tail1771.sh <run dir>): waits for post1771's rc file; if the finisher
  ended 75 it starts fin, eq and post again by itself (at most 20 tries). The hand-off waits on
  `ttp detach --check tt-project/state/runs/6995/tail1771.rc` (rc 0: rows, pairs and sheets are there; 1: read the logs).

## State at 09:18 PST (run 7003, woken by the spec's update of message id 5339)

- Nothing new rendered. fin1771 is at step `pack`: it waits for the yyz2-d30u08 lock (exclusive, so no CPU step of ours
  runs beside another task's timing job), held by task 1770's chain1770 since 09:10 PST, 1 ahead of us. Then 3 packs
  (the 3 small + 2 full clips) cross the slow route; as-served frames are task 1712's (sha256 equal), reuse done 09:11.
  tail1771 restarts fin, eq and post after a busy lock. Wait check: `ttp detach --check tt-project/state/runs/6995/tail1771.rc`.
- The update adds two things to the ROWS note and one to the serving note:
  1. Stage split of the 3 small + 2 full clip (from SECONDS.md, device job t1771-em-b1771-1-165810, residue 0.000 on
     each seed): seed 44: 3 x 0.664 (1.99) + 2 x 1.873 (3.75) + upscale 0.30 + between forwards 0.25 + encodes 0.47 +
     decodes 1.55 + rest 0.07 = 8.36 s. Seed 42: 2.01 + 3.74 + 0.28 + 0.26 + 0.46 + 1.56 + 0.07 = 8.38 s. Seed 43:
     2.00 + 3.72 + 0.30 + 0.27 + 0.47 + 1.56 + 0.06 = 8.38 s. Mean 8.37 s; as served 9.26 s; 4 + 2 9.07 s.
  2. The gap line (target 8.0 s, message id 3131): 3 + 2 is 0.37 s over. Open cuts, seconds a clip:
     - one small forward fewer (2 small + 2 full): about -0.67 s, estimated from this job's 0.664-0.670 s a small
       forward, so about 7.70 s; not rendered, its picture is unknown.
     - the learned upscale (0.28-0.30 s) with a trace: about -0.2 s, task 1329's estimate; the trace is not built.
     - set-up between forwards: 0.25-0.27 s in the split clip against 0.06-0.10 s in one pass; up to about -0.17 s,
       estimated; no cut built.
     - encodes 0.46-0.47 s (0.35-0.36 s in one pass): the text encode (0.37 s) is saved only from the third equal
       request (task 1329: 0.385 to 0.019 s); a stream sends new pictures, and this job encoded the text anew each clip.
     - decodes 1.55-1.56 s: tile overlap 32 is on already; read-back and join measured as no cut (task 1329).
     - measured and missed, not open: one full forward fewer (3 small + 1 full: 7.53 s on 12-05, task 1316, missed the
       rule on seed 44; 4 small + 1 full missed on both seeds); Sol attention on late forwards (flicker up, task 1316);
       one pass at 3 full forwards (detail down).
     - Left: 0.37 s. The two host-side estimates sum to about 0.37 s at best; a safe margin under 8.0 s needs one
       small forward fewer, which needs its own render and rows.
  3. The note to the serving project (`ttp note --reply 41be99d1121d657c`) says: serving a split recipe for first+last
     and stream clips goes on the owner's agent's word after the serving project's one-box proof and the agent's look.
     It names no other hold (memory: fact-correction-message-id-5339-09-01-pst-12-13-the-u.md).
- Next: when the wait check exits 0, read measures/em-b1771/TABLE.md and eq/EQ.md under
  /home/smarton/fasth3/data/stream-3p2, verdict per figure and seed by RULE-1771.txt (as-served spreads in the section
  above), `ROWS stream 3+2:` note with 1 and 2, the reply with 3, `SENT stream 3+2:` note, `ttp obligation receipt o779`,
  remove this task's files on the box under its lock (own files only, `find -xdev`), `ttp machines change close 9961`,
  hand off done with `message` and cells stream32-s42, stream32-s43, stream32-s44, stream32-seconds.

## Result at 10:40 PST 12-13 (run 7025): 3 small + 2 full holds

- Verdict by RULE-1771.txt: 3 small + 2 full is better than the as-served clip on every rule figure on each of seeds
  42, 43 and 44, and level with 4 small + 2 full. No miss.
- Seconds a clip (seeds 42 / 43 / 44, residue 0.000 on every row): 3 + 2 8.38 / 8.38 / 8.36 (mean 8.37, load 14-16);
  as served 9.26 / 9.27 / 9.25 (9.26, load 21-30); 4 + 2 9.05 / 9.09 / 9.07 (9.07, load 12-14). Gap to 8.0 s: +0.37 s.
- Stage split of 3 + 2, seed 42: 3 x 0.670 = 2.01 + 2 x 1.869 = 3.74 + upscale 0.28 + between 0.26 + encodes 0.46 +
  decodes 1.56 + rest 0.07 = 8.38.
- Rule-encode rows, seeds 44 / 42 / 43, as served | 4 + 2 | 3 + 2:
  - text flicker 0.42/0.41/0.41 | 0.29/0.29/0.28 | 0.30/0.28/0.27; leaves 0.31/0.30/0.31 | 0.25/0.23/0.23 | 0.24/0.23/0.23
  - largest luma offset -7.71/-7.83/-7.83 | -5.9/-6.0/-5.7 | -5.85/-5.97/-5.85
  - sharpness f8, f24: 0.83,0.84 / 0.85,0.83 / 0.83,0.82 | 0.95,1.06 / 0.96,1.00 / 0.98,1.02 | 0.91,1.04 / 0.99,1.00 / 1.01,1.02
  - last-frame offset -7.11/-7.16/-7.27 | -5.2/-5.3/-5.2 | -5.23/-5.42/-5.36; PSNR to the last picture 27.6-27.7 | 28.8-28.9 | 28.7-28.8 dB
  - pulse as delivered 0.142/0.145/0.133 | 0.104/0.103/0.099 | 0.106/0.103/0.103; background: still camera on every clip
  - absolute bars of task 1712's RULE.txt: as served misses A, B1, B2, B3; 3 + 2 misses A, B1, B3 (as 4 + 2 does).
- Equal encode means (text | leaves | pulse): as served 0.256 | 0.197 | 0.084; 4 + 2 0.188 | 0.159 | 0.070;
  3 + 2 0.188 | 0.159 | 0.073; Console 0.235 | 0.222 | 0.008.
- VBench subject / background / imaging means: as served 0.980 / 0.987 / 0.782; 3 + 2 0.979 / 0.987 / 0.784 (largest
  drop: subject -0.0012 on seed 43). Not a rule figure; no floor on record for this job kind.
- Stills (my read of sheet-1771-s{42,43,44}.png at frames 8, 24, 120, 235; no person watched a clip): no seam or
  artifact in 3 + 2; fur at frames 8 and 24 sharper than as served, level with 4 + 2; at frame 120 the arms differ in
  content (a blink), a different motion path.
- Sent: `ROWS stream 3+2:` note (text: tt-project/state/runs/7025/rows.txt); keys to the serving project as note
  162008de7ee76d30 (reply to 41be99d1121d657c); `SENT stream 3+2:` note; obligation o779 receipt filed.
- Box: this task's files on yyz2-d30u08 (in/t1771, bin/job1771.sh, tasks/t1771.env, t1771, jobs/t1771-*) removed at
  10:36 PST under the box's lock; tree-3dba04a274bc kept because running task 1769's tasks/t1769.env names it
  (ledger entry 9974, ends 12-16 10:37 PST; 9961 closed). The removal command's guard was chained with `;`, so the
  removal ran though the guard returned 1 (its process check matches the command's own shell); the read-only look two
  minutes before had shown no link and no process, and only the six paths of this task went.
- Tables: /home/smarton/fasth3/data/stream-3p2/SECONDS.md, measures/em-b1771/TABLE.md, eq/EQ.md. Pairs and sheets:
  /home/smarton/fasth3/private/eros-mystic-levers/pair-em-b1771-s{42,43,44}.mp4, pair-42v32-1771-s{42,43,44}.mp4,
  sheet-1771-s{42,43,44}.png.
- Left for a later task: 2 small + 2 full (about 7.70 s by the split, not rendered); serving 3 + 2 waits on the owner's
  agent's word after the serving project's one-box proof and the agent's look.
