# t1768 notes (HyperFlow reference-to-video darkening)

State at 09:40 PST 12-13 (run 7005):
- Rule file RULE.txt committed 9f893e61d285 (09:28 PST), before any clip. Never rewritten.
- Note to sulphur ec0b5af4af092ea2 asks for the sheet case (pictures, prompt, request, clips, rows). Read by its daemon, no answer yet.
- `RATE: hf ref2v 09:29 PST` posted.

Records finding (the cheapest authors' read, task 1659, /home/smarton/fasth3/data/t1659/read/READ.txt):
- HyperFlow on the references transformer, ex4 first+last anchors, seed 44, 243 frames, 1344x768, same noise.
- Authors' code on CPU, mean luma against its own frame 0: frame 24 -4.16, frame 120 -5.49.
- Ours (tree bb3645e89ac9, blx04 job 203, arm hfr-fl of task 1524): frame 24 -3.44, frame 120 -4.95.
- Against the first picture (128.54): authors -2.19 / -6.35 / -7.68 at frames 0 / 24 / 120; ours -3.05 / -6.49 / -8.00.
- So on this one seed the authors' code itself darkens by rule D1, and ours is within 0.3 of it at frames 24 and 120
  (0.86 lower at frame 0). Caveat: the scene moves, the whole-frame mean carries content too.
- No sheet-only HyperFlow clip on record.

Next step:
1. Device job 1: HyperFlow 8 ref2va at the ltx-rt tip on yyz2-d30u08 (lock yyz2-d30u08), the sheet case, 243 frames,
   seeds 42-44, as-served defaults. Driver modelled on tt-project/t1524/drive_t1524.py arm j3; job pattern of
   tt-project/t1769/{stage,send,job}1769.sh.
2. Notes FIRST / ROWS / ROWS next, same rows to sulphur; the 08:40 update (ROWS hf8 frame0).
3. result.json in the run folder; ttp obligation receipt o772.
