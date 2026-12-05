# Task 1365 notes (state at 13:47 PST, 2026-12-05): FINISHED, hand-off done

Reads only, CPU only, nothing to land (no_push).

## Result
- Rule: /home/smarton/fasth3/private/erosmax-wobble-refs/RULE-REFS.txt (4 dated additions, sha256 files beside it;
  Additions 1 and 2 before any reference number, 3 and 4 after and deciding nothing).
- Table: TABLE.txt and table.json in that folder; SHAPE.txt (the 17-shift shape, for information); ANSWER.txt.
- TT Console LightX2V: cannot be decided (encode). Check clip lx-s43 reads 1.87 as served, 1.22 after a re-encode
  with the Console's settings (crf 23, B-frames), 1.14 at its mean bitrate. Console rows: s42 Rc 0.96, s43 Rc 0.94
  (move, no detection power), s44 R 1.11 (still).
- Chili: cannot be decided (motion, weak row). Its encode passes (em-s44 2.11 -> 1.95 / 1.93). s42 and s43 are not
  readable, s44 text Rc 1.21 (weak).
- For information, not counted: Chili's compensated rows have our 17-shift shape (corr +0.73 to +0.98, rank 1-2 of
  17) at the size of our own Mystic clips; the Console's still clip s44 has it too (+0.69, +0.72).
- No person looked at the clips. Nobody was contacted, nothing fetched, no device job, no render.

## How to re-run (all through harness/bin/fasth3-cpu, python = /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B)
- rows: refs1365.py rows OUT.jsonl tag=path ...  (scratch: /home/smarton/fasth3/data/t1365/{ours,check,refs}.jsonl)
- re-encodes: encode1365.sh console|chili SRC OUTBASE KBIT (from stored frames, -vsync 0); check1365.sh ran them
- table: table1365.py ours.jsonl check.jsonl refs.jsonl TABLE.txt table.json
- shape: shape1365.py ours.jsonl check.jsonl refs.jsonl SHAPE.txt

## Traps met
- Plain ffmpeg decode or re-encode of these mp4s gives 244 frames (one repeated); -vsync 0 gives the stored 243.
- /usr/bin/python3 -I has no numpy on this host; the venv above has.
- ttp detach options go before the job name; ttp machines change add --expires takes a delay like 14d.

## Ledger
- #7441 scratch /home/smarton/fasth3/data/t1365, #7442 output folder erosmax-wobble-refs.

## Left
- Nothing in this task. What would decide the question is in ANSWER.txt section 6 and the hand-off's follow-up.
