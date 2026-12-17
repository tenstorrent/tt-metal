# Task 2047: two reader columns (unread speech-level seconds, words heard in those spans), tasks 2003 and 2037 read again

State at 20:28 PST 12-16 (run 8284).

Done
- ROWS.md head with the rule, committed before any read (8882893e9015 at 20:22 PST, time line set right in 6308211635be).
- read2047.py (task 2003's read2003b.py + task 2037's gap, a word's cover capped at 1 s), run2047.sh (three batches,
  resumable), rows2047.py (table maker). Box folder: yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t2047 (ledger 11278).
- Pilot on voice-s42-plain gave task 2037's numbers again (9.1 s at speech level, 4.9 s unread, 20 words alone).
- Full read started detached 20:24 PST: `t2047-read` (log and rc in tt-project/state/runs/8284). The 12 task 2037
  clips are read (rows/read-t2037.jsonl; saved old reads of task 2037 beside it as rows/saved-t2037-*.jsonl).

Next
1. When `t2047-read.rc` exists (0): copy read-t2003.jsonl and read-t2003-long.jsonl from the box folder into rows/
   (`ttp lock --cpu yyz2-c31u02 -- rsync ...`).
2. `python3 -I rows2047.py rows/read-t2037.jsonl rows/read-t2003.jsonl rows/read-t2003-long.jsonl --
   <run 8284>/t2003-out/*.jsonl rows/saved-t2037-*.jsonl`; append its output and the reading BELOW the head of ROWS.md
   (head untouched); copy to /home/smarton/fasth3/private/audio-flash/ROWS-2047.md; tp-commit.
3. Reading for the chat: seed 42 clean; forms and lengths that passed; voice form on the final head (vf42-44); the
   limiter's "words not worse than before" guard (voicepad/pad43/pad44 against cv42-44); the second-pass fix (task
   1990: side against mid against the authors' sound; its clips are ErosMax, not read here).
4. `ttp note`, `tp-commit --check`, result.json (`message` for the chat, cells, no_push).
