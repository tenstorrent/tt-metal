# Task 1777 notes (ErosMax first+last stream: 2 small + 2 full)

State at 11:05 PST 12-13 (run 7031):
- Rule: RULE-1777.txt, committed c24eeaac0678 before any clip. Never rewritten.
- Scripts copied from t1771 with names changed (sed 1771->1777, stream-3p2->stream-2p2). drive1777.py has the new arm
  (token `ex4fl-10-f2r2-2p-s<seed>[-w]`). fin/chain/measure/secs/table edited for the arm. eq1777.sh and post1777.sh
  still name the old arms (edit: ARM f2r2-2p; 3+2 rows from /home/smarton/fasth3/data/stream-3p2).
- Nothing staged on the box, no device job, no note sent yet.

Plan:
1. `ttp note "RATE: stream 2+2 ..."`, then `stage1777.sh yyz2-d30u08 tree-3dba04a274bc` and a ledger entry for my files.
2. One device job: `ttp detach chain1777 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1777/chain1777.sh
   yyz2-d30u08 em-b1777 <12 tokens: f4-eu, f3r2-2p, f2r2-2p, each s44-w,s44,s42,s43>`.
3. After CHAIN_END rc=0: same1777.py (hashes against task 1771's results.jsonl), secs1777.py > SECONDS.md, FIRST note.
4. fin1777.sh (reuse, pack, fetch, unpack, measure, score --device), eq1777.sh, POST_WAIT=1 post1777.sh, tail1777.sh.
5. Verdict by RULE-1777.txt, ROWS note, note to sulphur only if it holds, box cleanup, result.json.

Data: /home/smarton/fasth3/data/stream-2p2/. Task 1771's: /home/smarton/fasth3/data/stream-3p2/.
