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

Added 22:05 EST 12-09 (after the serving project's reply 346751f4ab07d061, relayed by the coordinator):
- The f302 stage rows of its notes b21581ce3ae34a98 and 450ca2a6580859ec are log reads (its task 10048, f302's broker
  worker logs; text-encode seconds estimated).
- Its log read names server release 4317988a for f302's 12-07 jobs; its first note named f24efa8d53ce, whose feed S7 and
  T7 ran. 4317988a is an ancestor of f24efa8d53ce, neither has `_hold_bands`, and between them the feed path gained
  ToneHold's chroma gain step only (h3.py, h3_stream.py), so S7 does at least the 12-07 feed's work. The rule's result
  does not change: the band hold adds 1.522 s of median decode against S7 and 1.54 s against no callback (S9 - K).
  Asked which release it was: note 663fa6ae089fe1ce.
- The serving project's fix is on its main as 54ee0b576 (12:56 EST 12-09), a rebased copy of ba4b77836; 4c5419558 and
  ba4b77836 are on its branch t10048-pre-rebase-482843f40 only.

Added 22:10 EST 12-09 (after the serving project's note a61fc42974d19621, relayed by the coordinator at 22:07 EST):
- Settled: f302's 12-07 jobs 4600 and 4605-4607 ran server release 4317988a (the ltx-server-releases/4317988a path in
  f302's broker log 2026-12-07_192236_669.log, read by the serving project's task 10048). f24efa8d53ce is not the
  release those jobs ran.
- So S7 and T7 are "the feed of release f24efa8d53ce (19:09 EST 12-07, no band hold)", not "the 12-07 feed as served".
  The feed of 4317988a was not timed. The rule's result does not change, for the reasons in the lines above, and the
  serving project's log read of f302's 12-07 jobs shows the decode's wait (blend) at 0.02 s.
