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
