# Task 1397 state (run 5030)

Done 2026-12-06, about 01:25 PST. CPU only; no render, no device job, no code change; nothing to push.

- Rule: /home/smarton/fasth3/private/decode-joins/RULE-ENCODE.txt (00:38 PST, before any re-encode; never rewrite).
- Answer: ROWS-joins-encode.txt in this folder. Verdict: the model's own under one export, not ours.
- Strips: /home/smarton/fasth3/private/decode-joins/strips-1397-s44-F{68,153}-{sign,leaves}.png (strips.sh remakes them).
- Tables: table-out.txt (244-frame encodes), table-out-p243.txt (243-frame); frame types: frame-types.txt.
- Re-encoded clips in /home/smarton/fasth3/data/t1397 are deleted at hand-off (ledger entry 7530 closed);
  enc.sh and enc2.sh remake them (about 10 min under fasth3-cpu).
- Alignment: the served mp4s hold 243 frames; ffmpeg's default frame sync repeats the first (OFF=1 in joins.py,
  OFF 0 with -vsync 0).
- Open: nothing of this task. Proposals for the coordinator are in ROWS-joins-encode.txt (rest the decode-join
  work against TT Console; a three-job device step only if the 10-11% as served against speed defaults off
  should be settled; built main tree: tt-project/worktrees/t1205-main at ef845e9eb28a).
