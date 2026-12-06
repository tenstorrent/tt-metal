# task 1388 notes (times PST)
## Done
- Code LANDED: 8f7435b42188 on origin/ltx-rt (12-05 about 21:40). Sulphur note ff434fb0edb51947 (about 22:29).
- Jobs 179 and 209: arms A, B, C, D, F, G on seeds 42/43/44. No two-pass arm meets the six conditions (pose jump on
  seed 44 in all of them): they rest (23:00 addition): no 10-seed job, no recipe note. Rows notes: olderos-2p-arms2,
  olderos-2p-pairs2 (posted).
- Arm C (tx, text-only, one pass): closed. `ROWS olderos-textonly-motion` posted; shape note to sulphur 4a479f16b76345ae.
  00:05 12-06 update: nothing more on text-only (no reply to sulphur, no tree default, no job).
- `ROWS olderos-cuts` posted 23:34 12-05 (text: scratch/t1388-cuts-note.txt).
- Cut arm: blx04 job 227 (the ONE job; 12 clips, exit 0). `ROWS olderos-cut-arm` posted about 00:50 12-06 (text:
  state/runs/5033/note-cut-arm.txt). NO arm meets all six conditions: h3t (nodes 0 10 21 32, 7.58 s) misses i, ii,
  iii; h3a (0 12 24 32, 8.02 s) misses i, iii, v; h3b (0 14 28 32, 7.64 s) misses i only (seed 44, eyes open in one
  frame at frame 6: visible). No 10-seed job, no note to sulphur, no default change, no VBench for these arms.
- `ROWS outside-writes` posted (state/runs/5033/note-outside.txt), with line (G): 14 scored frame dumps deleted
  (5.3 GB), data folder 24 G -> 19 G. The two /tmp files of run 5022 are in the worktree's scratch/.
- Obligations o496 and o497: progress recorded in run 5033; receipts at the hand-off.
- MESSAGE.md: the chat message of the final hand-off (copied into result.json `message`).

## Running (detached, not mine to touch)
- New arms' VBench (D, F, G): fasth3-score lists (fast, dd0, dd1, dd2) and run 5010's post2 (pid 429607), which
  rewrites TABLE-{a31t,f24,f24t}.txt and then writes twopass/log/post-q3b.done. At 00:55 12-06: fast dims and
  motion_smoothness whole except F seed 42's fast dims (q.log empty); dynamic_degree in on seeds 42 and 44.

## Next
- Nothing more for this task after the hand-off of run 5033. The coordinator decides on a 3-forward grid job
  (small first step, late last node; follow-up in result.json) and on the 0.17 s decode overlap.
- To read the last VBench scores once post-q3b.done exists:
  `grep -n -A8 '^(g)' /home/smarton/fasth3/private/blur-olderos/twopass/TABLE-{a31t,f24,f24t}.txt | cut -c1-240`.
