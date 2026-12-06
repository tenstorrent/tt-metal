# task 1388 state (times PST) - run 5033, 01:38 12-06

Order in force: coordinator updates of 01:06 and 01:30 12-06 (items 1-6; 10-seed rows go to sulphur as a reply).

## Done
- Code landed 12-05: 8f7435b42188 on origin/ltx-rt. Two-pass arms A B D F G and text-only C closed.
- Cut arms (job 227): h3t misses i ii iii at 7.58 s; h3a, h3b not offered.
- Item 1: h3t sent to sulphur as an option (note 0f00342a64326405); sulphur's answer 0621b12c0013ccf3: no A/B
  for now, it decides on the 10-seed rows.
- RULE-2P.txt: addition of 01:20 12-06 appended before any render. "At most this one job."

## Running (detached; rc files in tt-project/state/runs/5033/)
- chain c1388ten2 -> blx04 job 245 (queued 01:24; 600 s preemptable): svr and h3t on seeds 45-51, h3c (0 8 24 32)
  and h3o (h3t + 32 px decode overlap) on 42-44, optional h3tt. End marker tt-project/t1388/c1388ten.done.
- post1388ten (post1388ten.rc): after the marker writes TABLE-h3t.txt (10 seeds), TABLE-h3c/h3o/h3tt.txt,
  SEAM-h3o.txt, the *-3seeds copies, twopass/log/post-ten.done. The wake waits on this rc.
- vbh3t (vbh3t.rc): dynamic_degree of h3t s42-44 of job 227 (exabox job 259514).
- vbten1388 (vbten1388.rc): after post-ten.done, dynamic_degree of sv/h3t s45-51 and h3c s42-44.

## Next (detail: NOTES.md "Next")
1. Job 245's outcome (c1388ten.log, c1388ten.done; a failure: last 20 log lines + first error line).
2. Read the tables capped; look at the sheets of seeds over the pose line; write look-h3t.json, look-h3c.json;
   rerun the tables.
3. Post `ROWS olderos-h3t-10seeds`; reply to sulphur (`ttp note --reply 0621b12c0013ccf3`, [Authored by AI]);
   post `ROWS sulphur-note olderos-h3t-10seeds`.
4. End condition of item 5 (3+ of 10 seeds over the pose line with a visible jump, or still-window flicker over
   1.10 of served): one withdrawing line to sulphur, end the arm.
5. Post `ROWS olderos-h3t-motion` (3 clips now, 10-seed clips when vbten1388 ends).
6. Item 4 only if the rows confirm h3t or h3c: the (10, 1344, 768, 3) overlap cell as one small commit, landed.
7. Final hand-off: MESSAGE.md reworked, result.json done.
