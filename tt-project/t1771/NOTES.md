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
