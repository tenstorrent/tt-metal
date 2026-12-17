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

## State 17:42 PST 12-16 (run 8199)
- Console arm done: one POST, job d104ea9e-2ece-41ef-ba97-6dd46591ac7b (read twice: the first read had no video_url yet). Clip in data/t2028/out/console/.
- ErosMax pair done on yyz2-c21u08: broker job 353 (tag c21-pair-1, rc 0), tree 4f60c90b109a; clips back in out/v1t/, lane copies removed (209 G free). Ledger #11236 (lane folder) still open.
- Read/deliver kit: read2028.py, stage-read2028.sh (ASR on yyz2-c31u02), local-read2028.sh, pic2028.py, deliver2028.py, finish2028.py, arms.tsv.
  Re-run as arms land: `timeout 230 python3 -I -B tt-project/t2028/deliver2028.py` (skips finished arms).
- Delivered so far in /home/smarton/relayer-momo/mallow/harry/: a, b, g (mp4, wav, png), ROWS.txt, INDEX.txt.
- blx04 chain (t2028-chain, pid 2142402) still waits at `ttp occupancy` (live stream since 17:14 PST); nothing submitted.
- Coordinator update 17:23 PST: send arms to yyz2-c21u08 where the model is staged (HyperFlow is there; check LightX2V, Flash, full H3), then idle guest boxes via t1597/t1598/t1599 lane scripts; keep blx04 chain for the rest; one `ttp note` saying which arm goes where.
- Next: check models on the lane, send what can go, ROWS note (1/n), superseded line in mallow/INDEX.txt, obligation progress o1099, result.json (waiting + finisher).
