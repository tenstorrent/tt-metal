# Task 1360: ErosMax sign-text pulse across seeds, scenes and arms

State file of the task. Times PST.

- Rule: /home/smarton/fasth3/private/erosmax-wobble-seeds/RULE-SEEDS.txt, sha256 1910f029b6b1e1ad... (RULE-SEEDS.sha256).
  Written 10:19 PST 12-05, before any clip was opened (its header says 10:30 PST: a wrong label, the file's mtime is
  10:19). Never rewritten.
- Script: tt-project/t1360/seeds1360.py (list, rows), run-rows.sh (detached job `rows1360` of run 4895:
  pass 1 reads the kept mp4s and the lossless clips, pass 2 makes and reads the x264 exports of the lossless clips).
  Data: /home/smarton/fasth3/data/t1360 (LIST.jsonl 285 clips, ROWS.jsonl, x/ exports). Ledger entry 7420 on blx04.
- Exports named in rows: lossless; kept1324 / kept1324s = task 1324's kept mp4 and .sharp.mp4 (x264 veryfast crf 17
  mbtree=0, no bframes=0); e1324 / e1324s = the same line made here from lossless frames; esrv / esrvs = serving's line
  (bframes=0) from lossless frames, raw and with unsharp=5:5:0.5:5:5:0.
- Trees of the clips: tasks 1236, 1280, 1205 on ltx-rt 51a4e808fa4c; 1315, 1317, 1324, 1328, 1334, 1352 on f08d45a1ebf1
  (old chunk join); 1320, 1321 on 1f60777b73a1 (new join). ltx-rt tip at 10:25 PST: 91179de6a19a.
- On disk, two passes 8+3 LCM (ErosMax, hedgehog start picture) is lossless at seeds 42 and 44 only.

## Next
1. `ttp detach --check .../runs/4895/rows1360.rc`, then table1360.py on ROWS.jsonl -> the FIRST: note.
2. Stop condition of the rule; the card's settings beside ours (CARD section below).
3. Only if not stopped: one blx04 job (600 s, preemptable), seeds 44, 42, 43 + one more scene.

## State at 11:02 PST 12-05 (run 4895)

Step 1 is done: `/home/smarton/fasth3/private/erosmax-wobble-seeds/TABLE.txt` (written again by `tt-project/t1360/table.sh`).
The `FIRST:` note went out at about 10:45 PST; `ttp obligation progress o497` recorded then.

Findings from the clips on disk (lossless unless named; P = pulse on the sign text, R = ratio):
- General over seeds: yes. Stream (first+last-frame) clips are still on all 10 seeds: R 2.38-2.59 on every seed
  (kept mp4s of task 1324), R 1.95 on 5 of 5 lossless seeds. Start-picture clips: the camera moves on 8 of 10 seeds
  (only 44 and 48 are still), R 1.6-2.4 on every still row.
- Scenes: 4 of 4 rows from 2 other scenes (ex1s, ex2fl) read R >= 1.3. LightX2V has it too (P 0.26, R 1.45).
- Arms, start picture, seed 44: 8+3 LCM 0.390 < 8+3 Euler 0.418 < one pass 8 0.519 < one pass 6 0.533 < bicubic
  8+3 0.573 < one pass 4 0.601. No arm has 3 shared still seeds against 8+3: no rank by the rule.
- Arms, streams, seeds 42-44: floor 0.38-0.39 on every arm that ends with a low-sigma full-size forward (gb 0.380,
  8+3 0.391, r347 0.392, 2p4 0.392), served one pass 4: 0.604-0.607. plain (0.59-0.67) moves on no arm, so the
  rule's line 2 is met by none on lossless frames.
- Kept mp4s, 10 seeds, against the served stream step: 3 small + 1 full reads better by all four lines
  (P 0.322 against 0.381, plain 0.215 against 0.265, 10 of 10 seeds; 7.10 s against 9.97 s).

Stop condition (RULE-SEEDS.txt): (a) not met, the pulse is on every seed. (b) not met by the letter: no arm on disk
beats 8+3, but the card (README line 25: "Samples LCM/simple, 8-12 steps") names 12 small steps, which no clip on
disk runs and request key MINIMAX_H3_LOWRES_STEPS=12 can run. So the one blx04 job runs.

The one blx04 job: chain `a` (`tt-project/t1360/chain1360.sh a v1t PLAN.txt OPT.txt 1`, cap 1 job), detached as
`chain1360a` (rc: `tt-project/state/runs/4895/chain1360a.rc`). Tree f08d45a1ebf1, label v1t, first+last-frame
clips (still on every seed), same job reference 8+3 at seeds 44, 42, 43, then 12+3, the ex2 scene (8+3 and 12+3,
seed 42), refine start 0.2; optional: refine start 0.4, 4 refine forwards, Euler both passes. One pass 8 on
streams is on disk already (c8 0.510, e8 0.517, task 1315) and is not rendered again.
After the job `post1360.sh` (through fasth3-cpu) lists the clips again, reads the new rows and writes TABLE.txt
again (`POST-DONE` in `tt-project/t1360/a.post.log`). Clips: `/home/smarton/fasth3/data/t1360/out/v1t`.

Next step: read TABLE.txt sections T and S for arms f12-2p, f8d20-2p (and the optional ones) against f8-2p of the
same job; seconds per clip from `out/v1t/run.log` (`T1360 kept` lines); write the answer (result.json `message`),
`ttp obligation receipt o497`.
