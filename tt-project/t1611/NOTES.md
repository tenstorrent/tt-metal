# Task 1611 notes (02:50 EST 12-09)

Done:
- `tokens1611.py` runs the ltx-rt tip's own packing and ladder code on CPU (tree copy of five files from
  a29b7b89691c in /tmp/t1611_tree; tip b3c81d4fdda5 has the same five files) and wrote `shapes72.json`
  (216 rows: 72 shapes x text / start picture / first + last). Four device log lines match.
  Run: `HF_HUB_OFFLINE=1 FASTH3_CPU_THREADS=2 tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1611/tokens1611.py /tmp/t1611_tree tt-project/t1611`
- `table1611.py` wrote `/home/smarton/fasth3/private/flash/shapes-72/SHAPES-72.txt` (210 lines) from the JSON and
  the renders on record (its RENDERED map, read at 02:46 EST).

Results:
- Text: 9 of 72 shapes take a Flash rung with a short prompt (10 s, 14 s, 15 s at 1344x768, 1536x672, 768x1344),
  12 with prompts up to 3008 tokens (9 s at those sizes from 2879 tokens). 10 s 1536x672 takes 73728 (yes).
  13 s at 1024x768 / 768x1024 does not (75590 + prompt: 76800 on and off).
- First + last: 6 of 72 (10 s 77824, 15 s 113664 at the three large sizes). Start picture only: 0.
- Never rendered on against off: text 10 s 1536x672; text 10 s 768x1344 (pair queued in task 1603); text 9 s
  large sizes with 2879+ token prompts; first + last 10 s and 15 s at 1536x672 and 768x1344.

Sent (02:46 EST): the ROWS note (scratch/rows-note.txt) and the one reply to sulphur's note cfd3a8f842054801
(scratch/sulphur-note.txt, 3279 characters, queued as dc3e3b6b3c3bd317 behind the outbox limit), with the warm-up
question of the 02:38 EST update. Obligation o569: progress and receipt recorded.

Open after this task (hand-off follow-ups): sulphur's answer on the warm-up (an unwarmed rung goes to the
coordinator with the log lines); the 10 s 1536x672 pair; the lower bound for rung 73728; the four first + last pairs.

Clock: this run's commit titles 'notes of 03:05 EST' and 'notes of 03:15 EST', the first table's header (03:00 EST)
and the first o569 progress line (03:10 EST) carried guessed times; the clock read 02:48 EST when the notes were
sent and committed. The table was rebuilt with the right times (02:50 EST) and o569 got a corrected receipt.

## 02:52 EST: table brought up to task 1603's finished chain
- Task 1603's chain ended at 02:48 EST: seeds 42 and 43 rendered on and off for 15 s and 14 s (jobs 378, 389, 393,
  395), verdict not out. Its 10 s 768x1344 seed-44 pair was NOT submitted on blx04: its chain left it for lane box
  yyz2-c21u08, READY at 02:48 EST (tt-project/t1603/chain1603p.results).
- SHAPES-72.txt rebuilt with that (210 lines, 19295 bytes, sha256 d2830b8fcef41110...). The counts did not change.
  The note to sulphur (queued as dc3e3b6b3c3bd317) still says the 14 s off arm was queued: the table is the newer.
- Recommendations in the hand-off name lane box yyz2-c21u08 first (READY), blx04 through its broker second.
- Next step: none in this task after result.json. Open: the follow-ups in result.json (the 10 s 1536x672 pair, the
  lower bound for rung 73728, the four first + last pairs, reading sulphur's answer on the Flash warm-up).
