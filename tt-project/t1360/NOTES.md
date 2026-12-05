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
