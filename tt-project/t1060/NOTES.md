# t1060 notes (row 2: tt-metal main against ltx-rt)

State at 15:25 PST 2026-11-30 (run 3860): the task is finished. Read this first; do not redo finished work.

## Done
- main a98a1131f38ff0f681043e9516672fe3f5332eb7 built in `tt-project/worktrees/t1060-main` (rc 0, 13:38 PST).
  Cell `main-can-run` noted 13:20 PST.
- Rule: `RULE.txt` (c27d08860147) + addendum of 14:08 PST (907e586f34bb), both before any main clip.
- CPU post step `post1060.py` tested on stand-in clips (row 1's hf-served-sol posing as main: test only,
  never report those numbers), `post1060.ready` set, committed in 907e586f34bb.
- blx04 job 713 (hf.1, weights job): exit 7 at 14:11 PST as designed. HyperFlow transformer leaf whole in
  one job (534 tensors, 66,664,931,968 bytes; state 188 s, convert 321 s, save 127 s), cache_dict.json
  present, device closed clean. Stopped: "OutOfTime: text_encoder: 52 s left, its conversion takes about 350 s".
- HyperFlow on main: both clips after 4 jobs (713, 720, 724 exit 7; 726 exit 0 at 14:57 PST). Scored 15:00 PST,
  three `result:` notes sent by the chain. Fur windows matched at 0.988 and 0.95: none placed by hand.
- Run 3858 (15:00-15:10 PST): `post1060.py` now prints main's sigma grid (main's events carry t = 1 - sigma;
  the grid equals row 1's) and the PSNR between ltx-rt's own arms (the yardstick: exact against served dense
  17.2 dB on both seeds). `post1060.py hf` rerun, rc 0. Sheets looked at (an AI look). HyperFlow conclusion
  written in `ROW2-head.txt` (15:05 PST): SAME as ltx-rt, not absent, upstream of ltx-rt's changes; note
  `result: hyperflow-main conclusion` sent; `ttp obligation progress o278` recorded. No receipt yet.
- blx04 job 727 (lx.1, LightX2V weights): exit 7 at 15:06 PST as designed ("OutOfTime: weights written; the
  next job renders"; transformer convert 299.6 s).

## Final state (run 3860, 15:25 PST 2026-11-30): finished, nothing running
- LightX2V on main: jobs 727 (weights, exit 7 as designed) and 729 (both clips, exit 0 at 15:12 PST). Scored 15:15 PST
  by the chain; fur windows matched at 0.993 and 0.986, none placed by hand. Chain `chain1060` ended (`chain done fail=0`).
- By the rule LightX2V reads 'stronger on main' against ltx-rt's exact dense arm, on T only (+9.4%, +9.8%); the same
  against ltx-rt's dense arm at served math. HyperFlow: same. Overall: the fine noise is on main as on ltx-rt, so it
  is not from ltx-rt's changes; the shared H3 port, the weights or the models are left. Written in `ROW2-head.txt`
  (ANSWER and CONCLUSION, LightX2V, 15:19 PST); `ROW2-tail.txt` got the verdict/background and device-time lines;
  `post1060.py tables` rerun, rc 0; all 46 links of index.html resolve.
- Device time: 6 jobs (713, 720, 724, 726, 727, 729), 1986 s = 33.1 box-minutes.
- Left in place: the main build worktree `tt-project/worktrees/t1060-main` and main's weight cache
  `/home/smarton/fasth3/data/t1060` (118 G: LightX2V transformer 63 G, text encoder 47 G; blx04 change #6767, undo
  `rm -rf /home/smarton/fasth3/data/t1060`, ends 12-14) for a later main row (base H3 or 10Eros-Max Turbo).

## Reference (seed 42)
- Chili: T 0.447, fur F/A 2.13 / 3.27. ltx-rt HyperFlow at lossless (row 1): exact-dense T 0.267,
  fur 2.88 / 5.81; served-dense T 0.247, fur 2.66 / 5.51; served-default T 0.250, fur 1.90 / 4.11.
- ABSENT rule fires if main's seed-42 T <= 0.447 and fur F <= 2.13 while ltx-rt is above on one of them.
- ltx-rt LightX2V at lossless (row 1): exact-dense s42 T 0.235, fur 2.65 / 5.53; s43 T 0.174, fur 2.77 / 5.74;
  served-dense s42 0.262, 2.68 / 5.78; s43 0.185, 2.93 / 5.47; served-default s42 0.270, 2.91 / 6.15;
  s43 0.196, 2.92 / 5.60. Sigma grid [1.0, 0.94737, 0.85714, 0.66667, 0.0].
- HyperFlow on main (lossless): s42 T 0.254, fur 2.29 / 4.97; s43 T 0.116, fur 2.72 / 5.91. Verdict: same.
- LightX2V on main (lossless): s42 T 0.257, fur 2.68 / 5.58; s43 T 0.191, fur 2.89 / 5.93. Verdict: stronger on main
  by T against the exact arm, same against the served-math dense arm.
