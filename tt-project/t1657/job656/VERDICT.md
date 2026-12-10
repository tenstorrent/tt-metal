# t1657: verdict of the job with the serving callbacks (f201 broker job 656, 2026-12-09 21:18-21:24 EST)

Rule: ../RULE-cb.md as committed in f45b9449f667 (unchanged). It names blx04's device as the box; only the box
changed, to f201, by the coordinator's route change of 17:32 PST 12-09. f201 runs at a 160 W power limit: these
seconds are not set beside another box's.

Rows count (checked by judge1657b.py and by hand):
- all 12 timed clips repeat the frames and audio of blx04 job 485's same seed (K, S7, S9: arm K's video_sha;
  T7: arm A's), so seed 44 does too;
- every timed clip ran two passes with 11 forwards; S9's rows say band_hold true, S7's and T7's false, none broke;
- chips 32 of 32 before and after; the job ended rc 0 after 377 s (limit 600 s, preemptable); no clip was retried.

Medians of 3 timed clips (seeds 44, 42, 43), seconds:

| arm | decode | blend | callback | clip | 1-min host load |
|---|---|---|---|---|---|
| K: no callback, trim off | 1.081 | 0.011 | - | 13.54 | 2.3 |
| S7: feed of ltx_server f24efa8d53ce, trim off | 1.099 | 0.034 | 0.491 | 13.62 | 6.8 |
| S9: feed of ltx_server 7e905fb9e66c (band hold), trim off | 2.622 | 1.554 | 2.352 | 15.25 | 4.4 |
| T7: feed of f24efa8d53ce, the tree's trim on | 1.111 | 0.044 | 0.470 | 13.69 | 3.0 |

- The tree's colour trim: D(T7) - D(S7) = +0.012 s: cleared (line: 0.30 s or less).
- The server's band hold: D(S9) - D(S7) = +1.522 s: named (line: 0.45 s or more). All of it is blend, the decode's
  wait for its hand-out thread (+1.520 s); decode device (0.52-0.54 s) and readback join (0.43-0.45 s) are level.
- Loads of the compared arms differ by 2.4 and 3.8, under the rule's 10: neither comparison is weak.

Verdict (b) of the task: no commit of ltx-rt c66a4ba22f62..48f9f6a47a13 costs the time. The rise comes with the
band hold of server release 7e905fb9e66c, which runs in the frames callback on the decode's hand-out thread.

Not shown by this job: f302 itself; a real ffmpeg encode beside the decode (cat stood in); the feed of the serving
project's fix (its head 4c5419558, which holds its change ba4b77836 "a pinned stream's band hold and pin run on the
encoder's writer thread, not in feed"); the arm "band hold with the tree's trim also on" (the release's request_env turns the trim
off where its band hold runs, by reading h3.py 720-721; the serving project's logs do not record either flag).
