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
