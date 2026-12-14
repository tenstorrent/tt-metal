# Task 1919: Flash start + voice on ex1, the voice split (notes)

no_push: one measuring job and notes only. Nothing lands on ltx-rt. No verdict, no fix (ltx-rt-mac owns the diagnosis).

## State (14:50 PST 12-14)
- RULE.txt: the reading rule, committed 6ebf1c5d07f9 at 14:43 PST, before the job was sent. Not to be rewritten.
- Kit: drive1919.py (from tt-project/t1918/drive1918.py), box/job1919.sh, stage1919.sh, chain1919.sh.
- Clips of the one job, tag vs-f6-x483329, 6 dense forwards, 243 frames 1344x768, same keys, tree (c1386094baad over
  build a29b7b89691c), device set and noise rule as task 1918:
  1. no-voice: ex1 start picture + prompt, seed 42, the anchored picture is the only reference (task ref2va).
  2. other-voice: seed 42, the first 6 s of task 1749's voiceB-ref.wav (another speaker) as other6.wav.
  3. seed-43: the served job (ex1 start + voice6.wav) at seed 43.
  4. t1808-voice-full (extra): seed 42, task 1808's whole voice.wav (6.375 s). voice6.wav IS the first 6 s of that
     file, so the spec's cell (b) as worded is the same speaker; it is run as an extra and not counted as another voice.
- Box: yyz2-d30u08, files in task 1918's folder /mnt/raid/smarton/fasth3-d30u08/t1918 (bin/drive1919.py,
  bin/job1919.sh, in/other6.wav, job1919.sha256 added; task 1918's files unchanged). Broker state: tt-project/t1919/broker.
- Clips come back to /home/smarton/fasth3/data/t1918/out/vs-f6-x483329/; dense read to /home/smarton/fasth3/data/t1918/t1919/.

## Next step
1. `bash tt-project/t1919/stage1919.sh` (CPU only), commit job1919.sha256.
2. `ttp detach t1919-chain --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1919/chain1919.sh`
   (sends by 15:18 PST at the latest; adopts a sent job when launched again).
3. When the chain log ends `CHAIN DONE rc=0`: check rows.jsonl (hooked true; seed-42 clips video noise 86f4a49fd5b0211e,
   cond_first ccf474aaa6d04b64), read t1919/dense.json and the strips beside served-job, apply RULE.txt as written.
4. Notes: FIRST, ROWS flash voice split, replies to ltx-rt-mac (e507442db34a726d) and serving (3c9a6a880bf53886,
   else a2459e60c403ebbc). result.json with message, cells, no_push.

## Results
(none yet)
