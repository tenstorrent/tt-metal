# Task 1777 notes (ErosMax first+last stream: 2 small + 2 full)

State at 11:08 PST 12-13 (run 7031):
- Rule: RULE-1777.txt, committed c24eeaac0678 before any clip. Never rewritten.
- Scripts committed 8fbe1f6c7593 (all edited for the 2+2 arm; bash -n and ttp killscan clean). same1777.py checks hashes.
- RATE note sent about 11:03 PST. Order 5392 (11:06 PST): 2+2 goes on, same lines, pairs to the agent; acked.
- Staged on yyz2-d30u08 (stage1777.sh, base t1725/tree-3dba04a274bc, 0 files sent, hashes equal). Ledger entry 9979
  for my files there (in/t1777, bin/job1777.sh, tasks/t1777.env, t1777/). Tree tree-3dba04a274bc is ledger entry 9974.
- The one device job: chain1777 detached 11:05 PST (12 tokens, tag t1777-em-b1777-1-190503), job started 11:05:37 PST.
  Log tt-project/state/runs/7031/chain1777.log, /home/smarton/fasth3/data/stream-2p2/chain/<tag>.log; rc file
  tt-project/state/runs/7031/chain1777.rc (a later run: read CHAIN_END in the chain log instead).

Next step (exact): on CHAIN_END rc=0 run plan steps 3 to 5 below. Launch lines for step 4 as in t1771/NOTES.md
(`grep -n detach tt-project/t1771/NOTES.md`), names 1777.

Plan:
1. `ttp note "RATE: stream 2+2 ..."`, then `stage1777.sh yyz2-d30u08 tree-3dba04a274bc` and a ledger entry for my files.
2. One device job: `ttp detach chain1777 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1777/chain1777.sh
   yyz2-d30u08 em-b1777 <12 tokens: f4-eu, f3r2-2p, f2r2-2p, each s44-w,s44,s42,s43>`.
3. After CHAIN_END rc=0: same1777.py (hashes against task 1771's results.jsonl), secs1777.py > SECONDS.md, FIRST note.
4. fin1777.sh (reuse, pack, fetch, unpack, measure, score --device), eq1777.sh, POST_WAIT=1 post1777.sh, tail1777.sh.
5. Verdict by RULE-1777.txt, ROWS note, note to sulphur only if it holds, box cleanup, result.json.

Data: /home/smarton/fasth3/data/stream-2p2/. Task 1771's: /home/smarton/fasth3/data/stream-3p2/.
