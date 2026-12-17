# Task 2028: mallow render set on Harry's clip (5 s = 124 frames, first + last, seed 42)

State 17:21 PST 12-16 (run 8199):
- Inputs staged at /home/smarton/fasth3/data/t2028/in (prompt.txt landed 17:12 PST, first.png, last.png). Ledger change 11233.
- blx04 chain `t2028-chain` (chain2028.sh, detached from run 8199, pid 2142402) started 17:14:49 PST: J1 q7a:q4 + lx:lx4 + hf:hf8,
  J2 fl:fl6 + base:full50, J3 the ErosMax pair only if /home/smarton/fasth3/data/t2028/pair-at-blx04 exists (its text = the blx04 reason).
  It waits at `ttp occupancy` while a live realtime stream holds blx04. Steps: /home/smarton/fasth3/data/t2028/chain-steps.log; end: chain.done.
- ErosMax pair for the lane yyz2-c21u08: run2028c.sh written (tree 4f60c90b109a, build 91b739f8f40b). Lane verified ready 17:18 PST
  (209 G free, READY-erosmax, v1t leaf). Not yet staged or sent.
Next:
1. chainc2028.sh (sender through templates/broker-box/send.sh, tag c21-pair-<n>), stage $T/t2028 on the lane (job.env, job/, in/),
   ledger entry for yyz2-c21u08, `ttp detach t2028-c21 --step none --idle-ok ...`.
2. One Console request (console2028.py, duration 5, seed 42, Harry's first + last); no retry.
3. read/pic/deliver copies for /home/smarton/relayer-momo/mallow/harry/; ROWS note (1/n); the superseded line in mallow/INDEX.txt.
4. result.json (`waiting` on chain.done and c21.done while jobs run), no_push.
