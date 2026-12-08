# Task 1537 notes (run 5797)

State at 2026-12-08 15:16 EST.

## Done
- Step 1 rule: RULE-pop-L.txt, sha256 20bc4eb7652d42f70383d07f21caba7257e5d029dfdd4b8d371f3fb0b59c4b6b, commit 4ef7daa8a4ed
  (written before measuring). Measure tt-project/t1535/pop1535.py unchanged, sha256 4bb5ec5c149a062cbd5e7bd49db30115d98f53e5529e1e24e874f1e08c6946a3.
- Early read on the FIRST+LAST hedgehog clips (ex4fl), rows in pop-ex4fl.jsonl: 8 of 12 cells over the limit
  (H2 all three seeds, H8 seed 44, O2 all three, O8 seed 42); checks a, b, c pass. Sent as the FIRST note. Does not decide.
- Step 2 rule: RULE-pan.txt, sha256 e62a05c7cd7e32088b026273be971f8805c83d0b0a316b73e2d7fb8e57d6286b, written before
  any ex2s clip existed. Double picture is read by eye (task 1523 had no numeric measure; two helpers tried on task
  1523's opened ex2fl clips did not calibrate: dbl1537.py, dbl-calib.jsonl).
- Render chain: chain1537.sh, detached as chain1537 (log and rc in the run folder of run 5797). Job L = blx04 broker
  job 218 (submitted 15:09 EST), then job S. Each: one model load, warm clip, ex4s seeds 44/42/43, ex2s seeds 42/43/44.
  Outputs: /home/smarton/fasth3/data/t1460/out/L/L-<token>.yuv|.json, .../out/srv/srv-<token>.yuv|.json.

## Next step, in this order
1. chain1537.done must read 0 (else read chain1537.results, chain1537.log and the job's log; quote 20 last lines).
2. Noise hashes of L and S records agree per seed (ex4s and ex2s).
3. Export ex4s clips: fasth3-cpu python -I tt-project/t1345/measure1345.py export X.yuv PICTURE.png OUTDIR --arms raw
4. Binding pop rows: python -I tt-project/t1535/pop1535.py /home/smarton/fasth3/data/t1442/frames/ex4-first.png <exports and yuvs>;
   check b with tt-project/t1422/tpdip1422.py on the yuvs. Table like tt-project/t1535/TABLE-pop.txt. Do this BEFORE opening a pan clip.
5. MISS: stop; slow-motion pairs S left / L right (template tt-project/t1535/pairs1535.sh), proposal. No pan verdict, no step 3.
   HOLDS: RULE-pan.txt lines 1-3 on the ex2s clips, then step 3 (diff x8 under colour with date, box, release labels).
6. Reply to sulphur: ttp note --reply fb735ff8a237938c "... [Authored by AI]"; result.json with cells and no_push.
