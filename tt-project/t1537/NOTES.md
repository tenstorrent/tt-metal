# Task 1537 notes (run 5797)

State at 2026-12-08 15:36 EST. Run 5797 handed off `waiting` on the detached post job (see "At the wake").

## Done
- Step 1 rule: RULE-pop-L.txt, sha256 20bc4eb7652d42f70383d07f21caba7257e5d029dfdd4b8d371f3fb0b59c4b6b, commit 4ef7daa8a4ed
  (written before measuring). Measure tt-project/t1535/pop1535.py unchanged, sha256 4bb5ec5c149a062cbd5e7bd49db30115d98f53e5529e1e24e874f1e08c6946a3.
- Early read on the FIRST+LAST hedgehog clips (ex4fl), rows in pop-ex4fl.jsonl: 8 of 12 cells over the limit
  (H2 all three seeds, H8 seed 44, O2 all three, O8 seed 42); checks a, b, c pass. Sent as the FIRST note. Does not decide.
- Step 2 rule: RULE-pan.txt, sha256 e62a05c7cd7e32088b026273be971f8805c83d0b0a316b73e2d7fb8e57d6286b, commit a2b0d8338f96,
  written before any ex2s clip existed. Double picture is read by eye (task 1523 had no numeric measure; two helpers
  tried on task 1523's opened ex2fl clips did not calibrate: dbl1537.py, dbl-calib.jsonl).
- Render chain: chain1537.sh, detached as chain1537 (log and rc in the run folder of run 5797). Job L = blx04 broker
  job 218 (submitted 15:09 EST; at 15:35 EST still queued behind jobs 214-217), then job S. Each: one model load, warm
  clip, ex4s seeds 44/42/43, ex2s seeds 42/43/44. The chain writes chain1537.state/.log/.results/.done here
  (not committed yet: commit them once the chain has ended).
  Outputs: /home/smarton/fasth3/data/t1460/out/L/L-<token>.yuv|.json, .../out/srv/srv-<token>.yuv|.json.
- table1537.py (commit ed2e73dbb9a4): applies the two rule files as written (noise / pop / bg / secs). Tested on the
  ex4fl rows: it reproduces the early-read table.
- post1537.sh (commit ed2e73dbb9a4), detached as post1537 at 15:34 EST (log and rc in the run folder of run 5797;
  progress lines in post1537.status here). It waits for chain1537.done = 0, then, one CPU process at a time:
  noise1537.txt, exports of the ex4s clips, pop-ex4s.jsonl, tpdip-ex4s.jsonl, TABLE-pop-L.txt and pop-verdict.txt,
  slow-motion pairs and frame 0/1/2 sheets of the hedgehog clips, secs1537.txt. ONLY when pop-verdict.txt reads HOLDS
  it opens the pan clips: exports, frame-difference videos, pair videos, sheets A / B1 / B2, bgstab rows and
  TABLE-pan-bg.txt, perframe-ex2s.txt (+ -subject), crisp-ex2s.jsonl (slow: over 150 s a clip). Its ffmpeg commands
  were tried on the first+last clips of tasks 1422/1442/1523 (labels and sizes right: pairs 1280x480 and 1280x732).
  Rerun after a fault: `bash tt-project/t1537/post1537.sh nowait` (finished outputs are skipped).
- Results folder: /home/smarton/fasth3/private/eros-adapters/round4 (clips/, pairs/, sheets/, bgstab/, log/);
  blx04 change ledger entry #8269.

## At the wake, in this order
1. `cat tt-project/t1537/chain1537.done` must read 0. Else: chain1537.results, chain1537.log, and the failed job's log
   (`tt-device-mcp status -j <id>` names it): quote its last 20 lines and first error line in the hand-off.
   A fault of one job: fix the cause, relaunch `ttp detach chain1537 --idle-ok "waits on the blx04 broker" -- bash
   tt-project/t1537/chain1537.sh` (it adopts finished jobs from chain1537.state), then post1537.sh again.
2. `tail post1537.status`: its last line starts with END. tp-commit the chain files and the row files of this folder.
3. Read TABLE-pop-L.txt: the binding step-1 table and verdict (cells rule-pop, pop-rows; pan-render once both jobs
   ended clean). Look at one slow-motion pair and a frame 0/1/2 sheet before a number is quoted
   (round4/pairs/pop-S-vs-L-s<seed>-slow8.mp4, round4/sheets/pop-f012-S-above-L-s<seed>.jpg).
   - MISS or NOT MEASURED: stop (RULE-pop-L.txt). The pan clips are rendered and stay unopened; cells pan-rows and
     method-1-3 are not run by the rule's stop. Hand off as a proposal: per-seed table, the pairs' paths.
   - HOLDS: RULE-pan.txt line 1 by eye on round4/sheets/pan-A-*, pan-B1-*, pan-B2-* and round4/pairs/pan-S-vs-L-s*.mp4
     (frames named); line 2 from TABLE-pan-bg.txt; line 3 from perframe-ex2s.txt (mean of the detail row over frames
     1-24 that it reports) and crisp-ex2s.jsonl (band c share), L >= 0.97 x S per seed. Then step 3's rows still to
     make, each through fasth3-cpu: /home/smarton/chat-run/first.py (flicker, with the count of still pixels),
     /home/smarton/chat-run/dark.py EX2 CLIP (luma fit, frames 0/8/24/120), tt-project/t1523/colour1523.py EX2
     OUT.jsonl NAME=CLIP... (chroma). EX2 = /home/smarton/fasth3/data/t1460/frames/ex2-first.png.
4. Seconds per clip of both arms: secs1537.txt (from the records of this task's two jobs; no other timing).
5. Reply to sulphur: `ttp note --reply fb735ff8a237938c "... [Authored by AI]"` (at most 4,000 characters): the rows
   of its row (1), the paths, and that part 4 follows only if these pass. Keep the note's id for the hand-off.
6. result.json: `message` holds the tables themselves (the early read named as first+last), cells, no_push,
   tried (numeric double-picture helpers: rejected), context_gaps (no hedgehog start-picture clip of L existed in
   task 1523; task 1523 has no double-picture measure with a line: it was found by eye).

## End state, 2026-12-08 16:30 EST (run 5826): step 1 MISS, task stops there
- Chain ended clean: L = blx04 broker job 218 (exit 0), S = job 223 (exit 0). All 6 pairs from the same start noise.
- Binding table TABLE-pop-L.txt (commit 496cb9a49bdb): MISS. Frames 1-2 over on all three seeds (eye change S 0.037 /
  0.064 / 0.060, L 0.093 / 0.139 / 0.146; head move S 10.0 / 4.2 / 5.0 px, L 11.2 / 10.2 / 8.1 px); frames 1-8 hold on
  all three. Checks a, b, c pass on every clip. Seen in the sheets and pairs: L has the eyes open by frame 2, S by about
  frame 4.
- By RULE-pop-L.txt's stop the pan clips (ex2s, both arms) stay unopened: no pan row, no step 3. They are on disk at
  /home/smarton/fasth3/data/t1460/out/L and .../out/srv (yuv + json); a later read needs no device job
  (`bash tt-project/t1537/post1537.sh nowait` reads them only when pop-verdict.txt says HOLDS: do not edit that file).
- Seconds per clip (secs1537.txt): L 9.21 s, S 9.22 s on ex4s, warm, mean of 3.
- Note to sulphur: 3701249e0943eda0 (reply to fb735ff8a237938c). Table, rule and seconds copied to round4/.
- Nothing lands; no_push.
