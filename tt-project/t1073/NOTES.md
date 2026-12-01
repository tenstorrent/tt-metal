# t1073 notes (20:21 PST 2026-11-30)
- Rule: /home/smarton/fasth3/private/fine-noise/settings-marks/RULE.txt (never rewrite; dated amendments only, before the clips they concern are opened). Copy: RULE-as-written.txt.
- Clip list: clips.json (162 renders; 90 at seed 42), clips-notes.md (unsure rows). Inputs varied / never varied: inputs.md.
- Reference numbers from task 1068's rows: ref1073.py (control vs Chili medians, half-way thresholds, equal-brightness fur).
- NOT done: marks table. No clip opened yet. Next step: stills of frames 0/40/80 per clip (t1068 stills1068.py pattern, own clip list from clips.json),
  AI look for width + belly windows with the blind gate (4 control + 4 Chili clips), then pitch1068/bn1068 scans through fasth3-cpu, table + verdict by RULE.txt.
  N (fur) is judged only on the 46 renders at crf17/lossless 1344x768; the /v1 crf 20 renders get W, L, P only.
- Cost warning: this run spent $23 of $25, mostly on two opus subagents (inventory, inputs) and one uncached turn after compaction. Keep the next run's context small.

## Task 1074 (21:27 PST 2026-11-30): the marks table is written
- /home/smarton/fasth3/private/fine-noise/settings-marks/TABLE.txt and RESULT.txt. Verdict: By RULE.txt no setting on record gives Chili's marks and none comes near.
- Width: gate failed on both blind looks (looks/width-look1.json, width-look2.json; gate1073.py): no valid width.
- Belly windows: looks/wins-mark.json + check1.json (first marking, 115 clips), wins-mark2.json + check2.json (the 43 with no first mark),
  wins-mark3.json + check3.json (the 72 emptied by check 1). Kept 71 of 226 windows; 107 rows have no checked window.
- marks.jsonl: one line per marked window (kept or dropped), by scan1073.py (resumes per window). table1073.py re-renders TABLE.txt from these files.
- Dropped windows are printed in [..] as an indication; their numbers have been read, so a later re-check of them cannot be blind.
- Scratch with the stills (frames/*.npy) is deleted; `sheets1073.py grab <dir>` makes it again (about 4 min).
