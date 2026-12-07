# Task 1437 state (Mystic CPU reference at 4 s beside the device clip). Written 09:35 PST 12-07, run 5246. Times PST.

## Rule (both written before any clip existed; noted by run 5201)
- RULE.txt sha256 f91b1dce96c6241b44d0cc767fa34bdbb5758456bdd7836cef4968a594b8ebc5
- RULE-ADDENDUM.txt sha256 d329f95478c3fa079804f467d9773e0f7e4d367c0979833ad16efe5a2def1c30 (held-frame share: a row only)

## Request (one for all three clips): hedgehog ex4 start picture alone, 4 s, 107 frames, 1344x768, seed 44,
one pass of 8 forwards, video shift 12, audio shift 3, weights v1tm025 (ErosMax v1t + Mystic at 0.25).
Sampler: EULER on all three (reference `--one-pass 8 --sampler euler`; device twins "euler (no sampler key)").
Sulphur's answer (note 8cb6934414fbe41c): Mystic is served with Euler on web, /v1 and streams. No arm is named
'as served' without its sampler.

## Reference render, cell ref-s44: RUNS
- Box yyz2-d26u02 (machine change 7800), folder /home/smarton/fasth3-ref1437, authors' code (ComfyUI), float32,
  26 threads on cores 6-31, start noise of the device twins (291b63a011ae4d3c / 52374fc7a3026b0c), one forward a piece.
- Started 06:50. Forwards 1-3 kept (4,165.6 / 4,167.6 / 4,215.1 s; pieces 4,216 / 4,181 / 4,227 s), forward 3 ended 10:21.
  Estimate: forward 8 ends about 16:15, clip on blx04 about 16:45; conservative 18:00.
- Look: `bash tt-project/t1437/bfstat1437.sh`; wait probe: `bash tt-project/t1437/probe1437.sh render`.
- Run 5280 (11:22): Mystic is low priority (user msg 3815), not dropped: the render runs on, no new device job;
  at its end the rows are posted in one run and the box folder removed. Render alive (forward 4 since 10:21),
  watcher alive (saw the box 11:16). `probe1437.sh final` reads the watcher's copy of the per-forward rows and
  ends the wait on FINAL, WAKE, a gone watcher, a box unseen for 100 min or no new row for 125 min.

## Device twins on blx04, cells dev-S-s44 and dev-O-s44: RENDERED, EXPORTED, READ BY EYE, ROWS POSTED (09:32)
- dev-S-s44: label mys, job 563, Euler, serving's base matmul (AGMM balanced, FF_UP lofi, SDPA lofi, QKV hifi2).
- dev-O-s44: label mysacc, job 582, Euler, serving's accurate matmul (AGMM accurate, FF_UP / SDPA / QKV hifi2).
- Tree f0920c13c067, build e73131f2687c. Their TT_DIT_CACHE_DIR was data/t1418/dit_cache: read only, nothing written.
- Files: /home/smarton/fasth3/private/mystic-ref/ (ROWS.txt, clips/, diff/, crops/, rows/, FILES.txt).
- Notes posted: `ROWS mystic-ref twin default`, `ROWS mystic-ref twin accurate-matmul`. Read: the twins look alike
  at 4x; O's thin lines +6-7 % (eyes 1.27 | 1.35, quills 0.89 | 0.94); no flash, no wall repaint at 4 s on seed 44.

## Scripts (only STATE.md and probe1437.sh are tracked; the rest is on disk in this folder)
- post1437.sh (export, rows, crops, diff videos, table), table1437.py (fixed in run 5246: reads rows/<clip>.<tool>.txt;
  adds the largest whole-frame change rows), crops1437.py (importable), so1437.py (S | O | difference sheets),
  tag1437.py (start picture | clips for any window), pair1437.py, bfenc1437.sh (encode on the box).
- watch1437.sh: STARTED 09:33 by run 5246 (`ttp detach --check tt-project/state/runs/5246/watch1437.rc`; state in
  /home/smarton/fasth3/data/t1437/state). It looks at the box every 5 minutes; at DONE it encodes there, copies the
  clip to data/t1437/ref/mystic-s44/, runs post1437.sh and writes state/FINAL; state/WAKE on FAILED, YIELD or no ssh.

## Left
1. When FINAL is there: read the crops and diff videos of the three clips by eye, then the rows (pair.json too),
   post `ROWS mystic-ref` with the verdict by RULE.txt (L1, L2; L3 a row only) naming hardware, seed, frames, size
   and what is not known; reconcile forwards x seconds + decode; the model-card lines (CARD.txt).
2. Clean the box (rm -rf /home/smarton/fasth3-ref1437), close machine change 7800, `ttp obligation receipt o569`.
