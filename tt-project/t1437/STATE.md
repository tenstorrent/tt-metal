# Task 1437 state (Mystic CPU reference at 4 s beside the device clip). Written 08:35 PST 12-07, run 5228. Times PST.
Read this first; bounded reads only (tail -c, head -c, grep -m).

## Rule (both written before any clip existed; noted by run 5201)
- RULE.txt sha256 f91b1dce96c6241b44d0cc767fa34bdbb5758456bdd7836cef4968a594b8ebc5
- RULE-ADDENDUM.txt sha256 d329f95478c3fa079804f467d9773e0f7e4d367c0979833ad16efe5a2def1c30 (held-frame share: a row only)

## Request (one for all three clips): hedgehog ex4 start picture alone, 4 s, 107 frames, 1344x768, seed 44,
one pass of 8 forwards, video shift 12, audio shift 3, weights v1tm025 (ErosMax v1t + Mystic at 0.25).
Sampler: EULER on all three (reference `--one-pass 8 --sampler euler`, ComfyUI scheduler simple; device twins
"euler (no sampler key)"). Serving's h3.py runs Euler for Mystic unless LTX_H3_RES_MULTISTEP=1 is set on the worker;
which one the Mystic workers run is asked of sulphur (coordinator, note 9a41bf54110cff91). No arm here is
res_multistep: if the workers run it, a res_multistep twin (plan letter S in drive_t1437.py) is a further arm.

## Reference render, cell ref-s44: RUNS
- Box yyz2-d26u02 (machine change 7800), folder /home/smarton/fasth3-ref1437, authors' code (ComfyUI), float32,
  26 threads on cores 6-31, start noise of the device twin (291b63a011ae4d3c / 52374fc7a3026b0c), one forward a piece.
- Started 06:50. Forward 1 of 8 took 4,165.6 s (piece 4,216 s), ended 08:01; forward 2 runs. Estimate: forward 8
  ends about 16:15, clip on blx04 about 16:45 (decode, encode, copy); conservative 18:00.
- Box check 08:20: no serving worker, no process with a chip open, guard1437.sh runs. Quad was told at 06:25 (run 5201).
- Look: `bash tt-project/t1437/bfstat1437.sh`; wait probe: `bash tt-project/t1437/probe1437.sh [render|twins]`.

## Device twins on blx04 (detached chain twins1437 of run 5201; `ttp detach --check tt-project/state/runs/5201/twins1437`)
- dev-S-s44: label mys, Euler, matmul switches AGMM balanced, FF_UP lofi, SDPA lofi, QKV hifi2 (the tree's defaults);
  job 563 completed 08:13: /home/smarton/fasth3/data/t1437/out/mys/mys-ex4-4-E-s44.yuv (+ .json). Not yet read.
- dev-O-s44: label mysacc, Euler, AGMM accurate, FF_UP / SDPA / QKV hifi2; job 582 queued since 08:13.
- Tree f0920c13c067 (copy under /home/smarton/fasth3/data/t1437/tree-f0920c13c067), build e73131f2687c.

## Staged, not started
- watch1437.sh (a detached watcher for notes, encode on the box, copy and post step): written 07:41, never run, untested.
- post1437.sh (export + rows; dry run on old clips under data/t1437/posttest), crops1437.py, pair1437.py, table1437.py.

## Other tasks' folders
- data/t1418/out/mys/mys-ex4-4-S-s4{2,3,4}.yuv: mtimes 01:49-01:50, before this task: run 5213 wrote nothing there.

## Left, one step a run
1. Twins: check both clips and their records, export (raw x264 veryfast crf 17 mbtree=0), device rows.
2. Reference: at DONE encode on the box (bfenc1437.sh), copy to blx04, rows of the three clips, crops, diff videos,
   ROWS mystic-ref note, files under /home/smarton/fasth3/private/mystic-ref/; reconcile forwards x seconds + decode.
3. Clean the box (rm -rf /home/smarton/fasth3-ref1437), close machine change 7800.
