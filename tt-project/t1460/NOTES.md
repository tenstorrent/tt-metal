# t1460: one pass of 3 Euler forwards (R) as the ErosMax stream candidate: the chained test

State at 14:45 PST 12-07 (run 5323).

- Rule written first: `/home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt`, block CHAINED TEST
  (sha256 89fbc8b25035fda3d4221150988413f91f655a382667daac37b052a57929da61). No line is rewritten after a frame is opened.
- Device: ONE blx04 broker job, 678, submitted 14:24 PST (chain `chain`, detached as `chain1460`; state in
  `chain.state`, log `chain.log`). 12 clips: v1t as served, face scene, seed 44, first+last, 10 s 1344x768;
  arms S (`f4-eu`), R (`f3-eu`), F (`f3r1-2e`), four chained clips each (plan-chain.txt: S block, R block, F block).
  Clip k starts on frame 242 of clip k-1; ends alternate fa-last, fa-first, fa-last, fa-first.
  Outputs: `/home/smarton/fasth3/data/t1460/out/srv/` (`<clip>.yuv`, `.json`, `renders.jsonl`, `done` or `stopped`).
- Read (CPU only, through fasth3-cpu): `post1460.sh` = raw exports, `grain1460.py series`, `joins1460.py` (rows by the
  rule), `sheet1460.py` (join1..3.png 3x crops, steps.png), `video1460.py` (joined-<ARM>.mp4, difference video below).
  seq1460.sh runs it after the chain when the file exists; marker `seq-chain.done`, then
  `/home/smarton/fasth3/private/fast-vs-full/headturn/chained/post.done`. Rows: `ROWS-chained.txt` there.
  `dry1460.sh` proved the read on task 1448's clips first (its files under data/t1460/test, removed afterwards).
- Wait probe: `bash tt-project/t1460/probe1460.sh chain` (exit 0 once seq-chain.done exists).
- Next: read ROWS-chained.txt and the sheets (at most 6 a run; pose.png was one), check rows against crops, post
  `ROWS fast-stream chained`, send R's keys to sulphur as a candidate if R holds or misses narrowly and still beats F
  for a stream, score clip 1 of R and S on exabox (`fasth3-score --exabox`), delete the lossless .yuv, post du -sh,
  `ttp obligation receipt o569`.
- R's keys: 3 forwards, MINIMAX_H3_LOWRES_STEPS=0, MINIMAX_H3_SAMPLER=euler (one pass, no refine), stream keys as today.
- Not in these clips: serving's export on stream clips (temporal filter, luma sharpen, frame 0 pinned). No arm is the
  model card's recipe (8 small + learned upscale + 3 refines with LCM).
- Data folder ledger entry: #7980 (ends 12-10 14:23 PST; undo `rm -rf /home/smarton/fasth3/data/t1460`).
