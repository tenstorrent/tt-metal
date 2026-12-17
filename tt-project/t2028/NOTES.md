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

## State at 17:52 PST 12-16 (run 8199, after the 6th compaction)

- Coordinator update of 17:23 PST: blx04 is held by a live stream; send what the lane holds to yyz2-c21u08, the rest to an
  idle guest box where our tree and model are staged, keep the blx04 chain queued for what is left.
- The lane yyz2-c21u08 holds LightX2V, HyperFlow and Flash (weights and weight-cache leaves; the spec's "ErosMax only" is
  out of date) on tree 4f60c90b109a, not base full H3's cache (`transformer_resident_adaln`) and not q7a (old 10Eros).
- New: `run2028m.sh` (lane job body, stages lx / hf / fl, refuses under 202 G free, stops a stage under 201 G, removes a
  weight cache folder it made) staged at `$T/t2028/job/`; `chainm2028.sh` (sender, tags `c21-rest-<n>`, state in
  /home/smarton/fasth3/data/t2028/c21m, installs each clip in out/<model>/ with `tree-<arm>.txt` = `4f60c90b109a <tag> <id>`
  unless blx04 made it first, removes the lane copies, writes /home/smarton/fasth3/data/t2028/c21m.done).
  Launched 17:50 PST as detached `t2028-c21m` (rc file runs/8199/t2028-c21m.rc).
- The blx04 chain `t2028-chain` still waits for the stream to end (J1 q7a + lx + hf, J2 fl + full50): it skips every clip
  that is back from the lane.
- Next: guest box check for full50 and q4 (read only JSON + kits t1597/t1598/t1599); the "which arm goes where" note; as
  clips land: arms.tsv (box yyz2-c21u08 and commit 4f60c90b109a for lane arms), `deliver2028.py`, a `ROWS mallow harry
  (2/n)` note, `ttp obligation progress o1099`; hand-off `waiting` on the rc files with `finish2028.py` as finisher.

## State at 17:56 PST (run 8199, after the 7th compaction)
- The lane sender of 17:50 PST (`t2028-c21m`) was launched without `--step none`: it sat in blx04's stream check and sent nothing.
  Stopped at 17:54 PST with `ttp detach --stop` and launched again as `t2028-c21n` (`--step none --idle-ok`, rc file
  runs/8199/t2028-c21n.rc): lane broker job 358 (tag c21-rest-1) for lx4, hf8, fl6 on tree 4f60c90b109a.
- Routing note posted 17:55 PST. Full H3 50 and old 10Eros can run only at blx04 (base H3 and q7a weight caches are nowhere
  else); the blx04 chain `t2028-chain` still waits for the live stream to end.
- Next: when `/home/smarton/fasth3/data/t2028/c21m.done` exists (or as arms land in out/lx, out/hf, out/fl): set rows d, e, h of
  arms.tsv to box yyz2-c21u08, commit 4f60c90b109a and the lane job id; run
  `timeout 230 python3 -I -B tt-project/t2028/deliver2028.py`; post `ROWS mallow harry (2/n)`; `ttp obligation progress o1099`.
- Hand-off if blx04 is still held: `waiting`, retry_when on `test -e /home/smarton/fasth3/data/t2028/chain.done`, then deliver and
  finish with finish2028.py (`--receipt o1099`, `--extra` with the real cell names).

## State at 18:04 PST (run 8199, 8th compaction: hand-off `waiting`)
- Lane job 358 (tag c21-rest-1, yyz2-c21u08, tree 4f60c90b109a, build 91b739f8f40b) rendered LightX2V 4, HyperFlow 8 and
  Flash 6; the route from blx04 to the Beanfield hosts was down about 17:58-18:01 PST (loopback forward refused), then
  back by itself; the sender `t2028-c21n` collected, installed the three clips into out/lx, out/hf, out/fl
  (tree-<arm>.txt names 4f60c90b109a c21-rest-1 358), removed the lane copies (209G free) and ended rc 0 at 18:01:36 PST.
- `t2028-after-lane` (after2028.sh) set arms.tsv rows d, e, h to yyz2-c21u08 / 4f60c90b109a (commit 9c3fba8f9060) and runs
  deliver2028.py (log /home/smarton/fasth3/data/t2028/deliver-180156.log); it posts the `ROWS mallow harry (2/n)` note
  and an o1099 progress line when the deliver ends.
- Left: old 10Eros (q4) and full H3 50 (full50). Their weight caches are only at blx04; the chain `t2028-chain`
  (pid 2142402, rc file state/runs/8199/t2028-chain.rc, end marker /home/smarton/fasth3/data/t2028/chain.done) still
  waits on blx04's live realtime stream (held since 17:14 PST). Its J1 and J2 now render only q4 and full50 (the other
  clips are there).
- Next step once chain.done exists:
  `bash tt-project/t2028/after2028.sh /home/smarton/fasth3/data/t2028/chain.done 3/n "c-old10eros-4 f-h3-full-50" 60`
  (delivers, posts the 3/n rows note and an o1099 progress line), then read ROWS.txt and INDEX.txt in
  /home/smarton/relayer-momo/mallow/harry/, check the rows (words 'not read' = yyz2-c31u02 was not reachable: run the
  deliver again), write the chat message (result.json `message`) and `ttp obligation receipt o1099 "<evidence>"`.
- Ledger entries left open: #11233 (blx04 data folder and delivery folder), #11236 (lane job folder), #11240 (reader
  folder on yyz2-c31u02, expires in 2 d).
